"""Keep each hand's standing behaviour while the other hand is commanded.

LiveSim.command() replaces the commands of both hands, and every command first
brakes all arms at their measured pose. Re-issued every 50 ms, that ratchets an
idle arm downward under gravity (about 2 cm while the other hand makes one
move), drops a pressing hand's force and lets a held object sag.

HandMux remembers what each idle hand should keep doing and turns it into a
small corrective command on every step:
- hold: stay at the anchored tool position and wrist angles;
- squeeze: the same, while keeping the jaw closing on a held object;
- press: push gently along a direction (a brace).
"""

import numpy as np

from harness.contracts import HANDS, check_hand
from motion.arm_index import ArmIndex


HOLD_GAIN = 4.          # 1/s: mm/s of correction per mm of drift
HOLD_MAX_MM_S = 12.
WRIST_GAIN = 4.         # deg/s per degree of wrist drift
WRIST_MAX_DEG_S = 7.


class HandMux:
    def __init__(self, sim):
        self.sim = sim
        self._arms = {hand: ArmIndex(sim.model, hand) for hand in HANDS}
        self._standing = {}
        for hand in HANDS:
            self.hold(hand)

    def standing(self, hand):
        return dict(self._standing[check_hand(hand)])

    def _anchor(self, hand):
        arm = self._arms[hand]
        return arm.site_xyz(self.sim.data), arm.joint_q(self.sim.data)[3:5]

    def hold(self, hand):
        """Stay where the hand is now, with the jaw at its current setpoint."""
        xyz, wrist = self._anchor(check_hand(hand))
        self._standing[hand] = {"mode": "hold", "grip": "hold", "anchor": xyz, "wrist": wrist}

    def squeeze(self, hand):
        """Stay where the hand is now and keep closing the jaw on what it holds."""
        xyz, wrist = self._anchor(check_hand(hand))
        self._standing[hand] = {"mode": "squeeze", "grip": "close", "anchor": xyz, "wrist": wrist}

    def press(self, hand, direction, speed_mm_s=2.):
        """Keep pushing gently along `direction` (a brace). Limited by the controller's lead bound."""
        check_hand(hand)
        if not 0 < speed_mm_s <= 5:
            raise ValueError("A brace presses at more than 0 and at most 5 mm/s.")
        direction = np.asarray(direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-9:
            raise ValueError("A brace needs a direction.")
        _, wrist = self._anchor(hand)
        self._standing[hand] = {"mode": "press", "grip": "hold", "velocity_mm_s": (speed_mm_s*direction/norm).tolist(),
                                "wrist": wrist}

    def settle(self, hand):
        """After an active move, keep the same behaviour but anchored at the new pose."""
        mode = self._standing[check_hand(hand)]["mode"]
        if mode == "squeeze":
            self.squeeze(hand)
        elif mode == "hold":
            self.hold(hand)
        else:
            self._standing[hand]["wrist"] = self._anchor(hand)[1]

    def hold_action(self, hand, grip):
        """This hand's standing correction, with the jaw command replaced (for jaw-only steps)."""
        return {**self._standing_action(check_hand(hand)), "grip": grip}

    def _standing_action(self, hand):
        entry = self._standing[hand]
        arm = self._arms[hand]
        wrist_drift = np.degrees(entry["wrist"] - arm.joint_q(self.sim.data)[3:5])
        rates = np.clip(WRIST_GAIN * wrist_drift, -WRIST_MAX_DEG_S, WRIST_MAX_DEG_S)
        if entry["mode"] == "press":
            velocity = entry["velocity_mm_s"]
        else:
            drift_mm = 1000 * (entry["anchor"] - arm.site_xyz(self.sim.data))
            velocity = HOLD_GAIN * drift_mm
            speed = float(np.linalg.norm(velocity))
            if speed > HOLD_MAX_MM_S:
                velocity *= HOLD_MAX_MM_S / speed
            velocity = velocity.tolist()
        return {"velocity_mm_s": velocity, "grip": entry["grip"],
                "wrist_pitch_deg_s": float(rates[0]), "wrist_roll_deg_s": float(rates[1])}

    def command(self, active, horizon_s):
        """Command the hands in `active` ({hand: action}); every other hand keeps its standing behaviour."""
        commands = {hand: self._standing_action(hand) for hand in HANDS if hand not in active}
        for hand, action in active.items():
            commands[check_hand(hand)] = action
        self.sim.command(commands, horizon_s)

    def idle(self, horizon_s):
        """Advance with every hand on its standing behaviour."""
        self.command({}, horizon_s)
