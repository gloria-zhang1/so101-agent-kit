"""The SO-101 arms through LeRobot (or the station twin): joint moves, reaching a point, the wrist,
the jaw, lifting under load and sensing contact.

Prototype path for real tasks. The owner approved dropping the slow guards on 2026-12-12: no
clearance gate, no tiny steps, no check-in before each step, no arm-to-arm check. It keeps what
costs no time: joint ranges, the turn-count reset before a fresh switch-on (a stale count sends a
joint to its end stop), and holding on an error instead of letting the arm fall.

Lifting under load (fixes the first real session, 2026-12-12): the motors run a P-only position
loop with a low gain, so a loaded joint needs a goal several degrees past where it should end up.
LeRobot's default goal cap kept the goal within 5 degrees of the joint, so the shoulder of an arm
stretched forward could never lift. Here the cap is 30 degrees and each joint gets a bounded,
learned goal offset (`bias`) that grows while the joint stays short of its goal. The offset is the
load estimate; `sense` reports it.

An arm stays up and holding between batches: a later process finds its motors on and carries on
from the goal they hold. fold() takes it back to the folded pose it started from.

Holding is measured, not remembered (2026-12-13, after a dropped lipstick went unreported and plush
ears read as empty). grip() reads the jaw now and compares it with this hand's empty close, measured
once per session (measure_empty_grip): how far the jaw stopped above it, whether the jaw is still
pushing on something (stalled short of its goal), and the jaw servo's current. Its verdict is holding,
unconfirmed (stopped just above the empty close: a soft or thin thing squashed nearly flat, or
nothing), empty, or open (the jaw sits where it was sent, so nothing holds it).

Joint angles are LeRobot degrees. They equal the URDF angles of station_kinematics: against the
saved station calibration the offset is under 0.3 degrees on every joint of both arms. Positions
are board_mm (station board frame, mm, +Z down) unless a name says base_m.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from motion import kinematics as kin
from motion import body as body_model
from world import station as stations
from perception.cameras import StationRays

ARM = kin.JOINTS                      # five rotary joints, in chain order
ALL = (*ARM, "gripper")
TICK_S = 0.05
TIP_DIR = kin._TIP / np.linalg.norm(kin._TIP)
# The jaw closes along the gripper link's x axis (the moving jaw hinges about its -y axis), measured
# from the Menagerie SO-101 model, whose gripper body frame is the URDF gripper link frame.
CLOSING = np.array([0.997, 0.0, -0.08]) / np.linalg.norm([0.997, 0.0, -0.08])
LIMIT_MARGIN_DEG = 2.0
ARRIVED_DEG = 3.0                     # a move counts as arrived when every joint is this close
SETTLED_DEG = 0.8                     # but settling keeps correcting until this close or timeout
SETTLE_S = 3.0
MAX_STEP_DEG = 30.0                   # LeRobot goal cap; 5 stalled a loaded shoulder on 2026-12-12
BIAS_GAIN = 0.3                       # per tick, per degree a joint stays short of its goal
BIAS_MAX_DEG = 20.0
CLOSED_EMPTY = 6.0                    # gripper reading (0-100) below this means the jaw closed on nothing
SQUEEZE = 8.0                         # hold the jaw goal this far inside a gripped object
SLIPPED = 5.0                         # the jaw closed this much past where it first gripped: the thing is gone
# Holding against this hand's measured empty close (gripper units; about 1.5 mm of gap per unit near closed).
HELD_MARGIN = 2.5                     # stopped at least this far above the empty close: something is between the jaws
EMPTY_MARGIN = 0.8                    # within this of the empty close: closed on nothing, or on something squashed flat
EMPTY_DEFAULT = CLOSED_EMPTY - HELD_MARGIN   # until a session's empty close is measured: the old 6.0 rule
PUSHING = 1.5                         # the jaw stopped this far short of its goal: something holds it open
EMPTY_MAX_AGE_S = 12 * 3600           # an empty close older than this belongs to another session
SQUEEZE_MA = 100.0                    # jaw current this far (and twice) above its empty-close current: squeezing something
                                      # (twin, 2026-12-13: 474 mA on a 9 mm plate, 58 mA on nothing; check on the real arms)
CURRENT_MA = 6.5                      # STS3215 Present_Current: mA per unit
DESCENT_LIMIT_MA = 1500.0             # SAFETY VALUE, the owner's approval 2026-12-15 (voice call, after the current traces):
                                      # feeling for contact, any arm joint drawing more than this ends the descent. Free air
                                      # drew at most 690 mA, table contact 1,320-2,139 mA; the servos' own cut-out is
                                      # Protection_Current 310 x 6.5 = 2,015 mA (2026-12-15: it tripped the right shoulder).
DESCENT_TORQUE_LIMIT = 700            # SAFETY VALUE, the owner's approval 2026-12-15 (chat, "Approve 70%"): while feeling for
                                      # contact, the shoulder lift and elbow servos' RAM Torque_Limit (per mille of the
                                      # servo's maximum torque) is capped at this, then restored. Uncapped contact pressed
                                      # 1.3-2.5 A. At 500 the current flattened at about 800 mA, and the left arm's far reach
                                      # stalled in free air 15 mm above the table and read it as contact (twice).
CAPPED_JOINTS = ("shoulder_lift", "elbow_flex")
HELD_STEP = 0.5                       # feeling for contact: a step that gains less than this share of the descent's
HELD_LAG_MM = 3.0                     # usual pace, with the lag over and grown by this much, is held back (a springy
                                      # contact still creeps; real right arm 2026-12-15: lag 3.6-3.9 mm on the table)
FEEL_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
PART_WORDS = {"shoulder_lift": "shoulder", "elbow_flex": "elbow", "wrist_flex": "wrist"}
TELEMETRY_S = 0.1                     # recorded trials: one joint reading per arm per 0.1 s at most
KEEP_OUT_MM = 70.0                    # the moving wrist and hand stay this far from the other arm's links
                                      # (2026-12-13: a right wrist camera nearly struck the folded left arm)
# The body model (motion.body): the arms' real shapes, wrist camera and tower included, kept this far apart
# surface to surface. None keeps the stick rule above (KEEP_OUT_MM around a line through the joints, no
# camera, no tower). The real arms keep None until the owner approves a margin; the twin uses
# BODY_MARGIN_TWIN_MM (the owner, 2026-12-14: the uniform 70 mm is too rigid; the jaws may touch tip to tip).
BODY_MARGIN_MM = None
BODY_MARGIN_TWIN_MM = 15.0
HOLD_JAW_GAP_MM = 0.0                 # holds between the hands: the two hands' jaws may touch; nothing else may
BODY_STEP_DEG = 5.0                   # body checks: one pose per this much joint travel (4 to 16 poses)
TABLE_FIX_MARGIN_MM = 30.0            # the table correction holds this far past the surveyed spots, then stays flat
TILT_EXPLAINS = 0.6                   # keep a surveyed tilt only if it explains this share of the scatter
DEFAULT_TILT_DEG = 60.0
CLOCK = time                          # the twin swaps in a simulated clock
# Gap (mm) between the fixed jaw and the moving jaw's tip at each gripper reading, from the Menagerie
# SO-101 model. On the real arms it is an estimate until measured.
JAW_GAP = ((0, 2.9), (5, 10.2), (10, 17.7), (20, 32.8), (30, 47.7), (40, 62.0), (50, 75.0), (60, 86.3),
           (70, 95.4), (80, 102.1), (100, 110.0))


# The jaws meet only at their tips (the owner, 2026-12-13, after a plush ear pushed deep into the jaw was
# missed). Gap (mm) left between the closed jaws' inner faces at each depth (mm) behind the tips, from the
# Menagerie SO-101 model at its full close (twin, 2026-12-13). A thing thinner than the gap at its depth
# is not squeezed: take thin or soft things at the tips, or take a thicker part.
JAW_CLOSED_GAP_BY_DEPTH = ((0, 6.1), (5, 10.7), (10, 11.3), (15, 15.3), (20, 16.1), (25, 16.8), (30, 17.4), (40, 20.5))


def closed_gap_at_depth(depth_mm):
    """How thick a thing must be to be squeezed this deep (mm) behind the jaw tips."""
    d, gap = zip(*JAW_CLOSED_GAP_BY_DEPTH)
    return float(np.interp(depth_mm, d, gap))


JAW_SHAPE_NOTE = ("The jaws meet only at their tips. Behind them the closed jaws leave a gap (about 11 mm at 5-10 mm "
                  "back, 15 mm at 15 mm back, 20 mm at 40 mm back), so a thin or soft thing that sits deeper in the jaw "
                  "is not squeezed. Take it at the tips (less press_mm, or a higher grip) or take a thicker part.")


def gap_for_gripper(value):
    g, gap = zip(*JAW_GAP)
    return float(np.interp(value, g, gap))


def gripper_for_gap(mm):
    g, gap = zip(*JAW_GAP)
    return float(np.interp(mm, gap, g))


class Unreachable(ValueError):
    """No joint solution puts the tool point there."""


class Blocked(RuntimeError):
    """A move stopped short even with the full load offset."""


def roboclaude():
    """The motor helpers already proven on real arms (motion/lerobot_arm.py, from the private station's
    arm_wave.py and first_move.py). Returned twice, in the old (wave, first) order."""
    from motion import lerobot_arm
    return lerobot_arm, lerobot_arm


def state_dir():
    """Where the real arms' measured state (fingertips, grips, tables) is kept: the station's own
    state/ folder, so it never mixes with another station's."""
    return stations.current().folder / "state"


class LeRobotBackend:
    """The real arms. One per process."""

    name = "real"

    def __init__(self, max_step_deg=MAX_STEP_DEG):
        self.wave, self.first = roboclaude()
        self.max_step = float(max_step_deg)
        self.state_dir = state_dir()
        self.motors_only = False      # True only for hello's dance on a station whose geometry isn't measured

    def make_robot(self, hand):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        port, name = self.first.arms(motors_only=self.motors_only)[hand]
        robot = SO101Follower(SO101FollowerConfig(port=port, id=name, max_relative_target=self.max_step))
        if not robot.calibration:
            raise RuntimeError(f"No calibration file for {name}. Run lerobot-calibrate first.")
        return robot

    def extra(self, robot):
        out = {}
        for register in ("Present_Temperature", "Present_Load"):
            try:
                out[register] = dict(robot.bus.sync_read(register, normalize=False, num_retry=1))
            except Exception as error:  # noqa: BLE001 - optional reading
                out[register] = str(error)
        return out


_BACKEND = None


def default_backend():
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = LeRobotBackend()
    return _BACKEND


def arm_points_board(hand, q_deg):
    """Board points (mm) along one arm: its joint origins and tool point, base first."""
    frames = Frames(hand)
    tip, origins, _ = kin._pose_and_axes(np.radians(np.asarray(q_deg, float)))
    return np.array([frames.to_board_mm(o) for o in origins] + [frames.to_board_mm(tip)])


def _segment_distance(points, polyline):
    """Smallest distance (mm) from any of points to the polyline's segments."""
    best = np.inf
    for a, b in zip(polyline[:-1], polyline[1:]):
        ab = b - a
        t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        best = min(best, float(np.min(np.linalg.norm(points - (a + t[:, None] * ab), axis=1))))
    return best


def tool_frame(q_deg):
    """Tool point (m) and the gripper link rotation in the base frame, for five joint angles in degrees."""
    q = np.radians(np.asarray(q_deg, float))
    pos, rot = np.zeros(3), np.eye(3)
    for angle, (xyz, rotation) in zip(q, kin._ORIGINS, strict=True):
        pos = pos + rot @ xyz
        rot = rot @ rotation @ kin._rz(angle)
    return pos + rot @ kin._TIP, rot


def tool_pose(q_deg):
    """Tool point (m) and finger direction (unit) in the base frame, for five joint angles in degrees."""
    pos, rot = tool_frame(q_deg)
    return pos, rot @ TIP_DIR


def table_angle(board_vector):
    """Direction of a board-frame vector on the table, in degrees in the tower-picture table frame:
    0 = to the right, 90 = away from the arms, 180 = to the left, 270 = toward the arms."""
    return float(np.degrees(np.arctan2(-board_vector[1], board_vector[0])) % 360)


class Frames:
    """The station board frame and one arm's base frame, from the saved calibration."""

    def __init__(self, hand):
        self.hand = hand
        self.board_from_base = stations.board_from_base(hand)  # mm
        self.base_from_board = np.linalg.inv(self.board_from_base)
        normal = np.asarray(StationRays().table_normal, float)
        self.down_in_board = normal / np.linalg.norm(normal)                          # board +Z is down
        self.down = self.base_from_board[:3, :3] @ self.down_in_board

    def to_base_m(self, board_mm):
        p = np.asarray(board_mm, float)
        return (self.base_from_board[:3, :3] @ p + self.base_from_board[:3, 3]) / 1000

    def to_board_mm(self, base_m):
        p = np.asarray(base_m, float) * 1000
        return self.board_from_base[:3, :3] @ p + self.board_from_base[:3, 3]


def solve_reach(target_m, down, *, roll_deg=0.0, seed_deg=None, limits_deg=None,
                max_tilt_deg=DEFAULT_TILT_DEG, seed_only=False, lean_deg=None):
    """Joint angles (five, degrees) that put the tool point on target with the fingers as near to
    pointing down as the arm allows, preferring solutions near the seed.
    lean_deg (five joint angles): point the fingers as those angles would at this pan instead, so the hand
    keeps that lean while the base turns (lift, elbow and wrist bend in one vertical plane).
    Returns (angles, position error mm, tilt from vertical, or from that lean, deg)."""
    target = np.asarray(target_m, float)
    down = np.asarray(down, float) / np.linalg.norm(down)
    lo = np.degrees(kin._LIMITS[:, 0]) + LIMIT_MARGIN_DEG
    hi = np.degrees(kin._LIMITS[:, 1]) - LIMIT_MARGIN_DEG
    if limits_deg is not None:
        lo = np.maximum(lo, [limits_deg[j][0] + LIMIT_MARGIN_DEG for j in ARM])
        hi = np.minimum(hi, [limits_deg[j][1] - LIMIT_MARGIN_DEG for j in ARM])
    if not lo[4] <= roll_deg <= hi[4]:
        raise Unreachable(f"Wrist roll {roll_deg:.0f} is outside its range {lo[4]:.0f} to {hi[4]:.0f}.")
    offset = target - kin._ORIGINS[0][0]
    yaw = float(np.clip(math.degrees(-math.atan2(offset[1], offset[0])), lo[0], hi[0]))
    starts = [] if seed_only else [np.array([yaw, *pitch, roll_deg], float) for pitch in
                                   ((0, 0, 90), (-20, 40, 60), (10, 10, 70), (-40, 65, -35), (30, -70, 45), (20, 30, 40))]
    seed = None if seed_deg is None else np.array([*np.asarray(seed_deg, float)[:4], roll_deg])
    if seed is not None:
        starts.insert(0, seed)

    def wanted(q):
        return down if lean_deg is None else tool_pose(np.r_[q[0], np.asarray(lean_deg, float)[1:4], q[4]])[1]

    def residual(q, w):
        p, a = tool_pose(q)
        return np.r_[target - p, w * (wanted(q) - a)]

    def search(starts):
        best = None
        for weight in (0.08, 0.03, 0.01):
            for start in starts:
                q = np.clip(start, lo, hi)
                q[4] = roll_deg
                for _ in range(120):
                    r = residual(q, weight)
                    jac = np.empty((6, 4))
                    for i in range(4):
                        dq = np.zeros(5)
                        dq[i] = 0.05
                        jac[:, i] = (residual(q - dq, weight) - residual(q + dq, weight)) / 0.1
                    step = np.clip(jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), r), -8, 8)
                    for scale in (1, .5, .25, .125):
                        trial = q.copy()
                        trial[:4] = np.clip(q[:4] + scale * step, lo[:4], hi[:4])
                        if np.linalg.norm(residual(trial, weight)) < np.linalg.norm(r) - 1e-12:
                            q = trial
                            break
                    else:
                        break
                p, a = tool_pose(q)
                error_mm = float(np.linalg.norm(target - p) * 1000)
                tilt = float(np.degrees(np.arccos(np.clip(a @ wanted(q), -1, 1))))
                travel = 0.0 if seed is None else float(np.abs(q[:4] - seed[:4]).sum())
                score = tilt + 0.02 * travel
                if error_mm <= 2.0 and tilt <= max_tilt_deg and (best is None or score < best[3]):
                    best = (q, error_mm, tilt, score)
            if best is not None:
                return best
        return None

    best = search(starts)
    if best is None and seed_only:
        return solve_reach(target_m, down, roll_deg=roll_deg, seed_deg=seed_deg, limits_deg=limits_deg,
                           max_tilt_deg=max_tilt_deg, seed_only=False, lean_deg=lean_deg)
    if best is None:
        raise Unreachable(f"No joint solution puts the tool point there with the fingers within "
                          f"{max_tilt_deg:g} degrees of vertical.")
    return [float(v) for v in best[0]], best[1], best[2]


class RealArm:
    """One arm. Use as a context manager; power_on() switches the motors on or carries on."""

    def __init__(self, hand, *, speed_deg_s=60.0, backend=None):
        self.hand = hand
        self.backend = backend or default_backend()
        self.wave, self.first = self.backend.wave, self.backend.first
        self.robot = self.backend.make_robot(hand)
        self.step = speed_deg_s * TICK_S
        self.speed = speed_deg_s
        self.frames = Frames(hand)
        self.goal = None
        self.bias = {j: 0.0 for j in ARM}
        self.start = None
        self.holding = False
        self.grip_offset_mm = 0.0          # held thing's centre: this far along the jaw axis from the tool point
        self.held_at = None                # gripper reading when the jaw first stopped on the thing
        self.held_by = "jaw"               # or "two_hand" (between both hands) or "soft" (squashed flat): not jaw-measurable
        self.others = None                 # set by the bench: () -> {hand: other arm's points}, for the keep-out
        self.empty_grip = None             # this session's empty close (reading, current), see measure_empty_grip
        grip = self._grip_file()
        if grip.exists():
            saved = json.loads(grip.read_text())
            if time.time() - float(saved.get("stamp", 0)) < EMPTY_MAX_AGE_S:
                self.empty_grip = saved
        self.motors_on = False
        self.continued = False
        self.stay = True
        self._limits = None
        tip = self._tip_file()
        self.tip_below_tool_mm = json.loads(tip.read_text())["tip_below_tool_mm"] if tip.exists() else 0.0
        self.table_fix = self._load_table_fix()

    # -- connection -------------------------------------------------------------------------
    def __enter__(self):
        self.robot.bus.connect()
        if not self.robot.bus.is_calibrated:
            self.robot.bus.disconnect(disable_torque=False)
            raise RuntimeError(f"The {self.hand} arm's motors do not hold the saved calibration. "
                               "Run lerobot-calibrate and press Enter at its first question to reload it.")
        self.restore_torque_limits()          # a cap a crashed run left on (torque_capped) must not carry over
        return self

    # -- torque limits (the servo's RAM Torque_Limit, per mille of its maximum) ----------------
    def torque_limits(self):
        """Each motor's present torque limit, or None when the bus cannot read it."""
        try:
            return {j: int(v) for j, v in self.robot.bus.sync_read("Torque_Limit", normalize=False, num_retry=2).items()}
        except Exception:  # noqa: BLE001 - reported as None; the caller decides
            return None

    def set_torque_limits(self, values):
        """Write each named motor's torque limit and check it took (acknowledged writes, then a read back)."""
        for joint, value in values.items():
            self.robot.bus.write("Torque_Limit", joint, int(value), normalize=False, num_retry=2)
        now = self.torque_limits() or {}
        wrong = {j: now.get(j) for j, v in values.items() if now.get(j) != int(v)}
        if wrong:
            raise RuntimeError(f"The {self.hand} arm's torque limits did not take: {wrong}, asked {values}.")

    def restore_torque_limits(self):
        """Put the arm joints' torque limits back to each servo's saved maximum (Max_Torque_Limit)."""
        try:
            top = self.robot.bus.sync_read("Max_Torque_Limit", normalize=False, num_retry=2)
        except Exception:  # noqa: BLE001 - nothing to restore against
            return
        now = self.torque_limits() or {}
        fix = {j: int(top[j]) for j in ARM if j in top and now.get(j) != int(top[j])}
        if fix:
            self.set_torque_limits(fix)

    @contextmanager
    def torque_capped(self, joints, limit):
        """Cap these motors' torque limits at limit for the block, then put back what they were. Yields the
        limits set, or None when they cannot be read (then nothing is capped)."""
        before = self.torque_limits()
        if not before or any(j not in before for j in joints):
            yield None
            return
        capped = {j: min(int(limit), before[j]) for j in joints}
        self.set_torque_limits(capped)
        try:
            yield capped
        finally:
            self.set_torque_limits({j: before[j] for j in joints})

    def __exit__(self, *exc):
        if self.motors_on and not self.stay and self.is_folded():
            self.robot.bus.disconnect(disable_torque=True)
            self._state_file().unlink(missing_ok=True)
            return False
        if self.motors_on:
            self._save_state()
        self.robot.bus.disconnect(disable_torque=False)
        return False

    def _state_file(self):
        return self.backend.state_dir / f"{self.hand}.json"

    def _tip_file(self):
        return self.backend.state_dir / f"tip-{self.hand}.json"

    def _grip_file(self):
        return self.backend.state_dir / f"grip-{self.hand}.json"

    def _save_state(self):
        self.backend.state_dir.mkdir(parents=True, exist_ok=True)
        self._state_file().write_text(json.dumps(dict(folded=self.start, holding=self.holding, goal=self.goal,
                                                      bias=self.bias, grip_offset_mm=self.grip_offset_mm,
                                                      held_at=self.held_at, held_by=self.held_by)))

    def save_tip(self, tip_below_tool_mm, source):
        self.tip_below_tool_mm = float(tip_below_tool_mm)
        self.backend.state_dir.mkdir(parents=True, exist_ok=True)
        self._tip_file().write_text(json.dumps(dict(tip_below_tool_mm=self.tip_below_tool_mm, source=source,
                                                    at=time.strftime("%Y-%m-%d %H:%M:%S"))))
        if self.table_fix is not None:          # measured with the old fingertip estimate: no longer true
            self._table_file().unlink(missing_ok=True)
            self.table_fix = None

    # -- table correction (step 3): heights against the real table, not the calibrated one ----------
    def _table_file(self):
        return self.backend.state_dir / f"table-{self.hand}.json"

    def _load_table_fix(self):
        path = self._table_file()
        if not path.exists():
            return None
        fix = json.loads(path.read_text())
        if abs(float(fix["tip_below_tool_mm"]) - self.tip_below_tool_mm) > 0.5:
            return None                         # surveyed with another fingertip estimate
        return fix

    def save_table_fix(self, fit, spots, source):
        """Keep a table_survey plane for this arm (the owner approved applying it on 2026-12-13): its tilt
        only when the tilt explains most of the spot-to-spot scatter, else just the mean offset."""
        uses_tilt = fit.get("tilt_explains", 1.0) >= TILT_EXPLAINS
        self.table_fix = dict(coef=fit["coef"] if uses_tilt else [fit["offset_mm"], 0.0, 0.0], uses_tilt=uses_tilt,
                              tip_below_tool_mm=self.tip_below_tool_mm, offset_mm=fit["offset_mm"],
                              tilt_deg=fit["tilt_deg"], tilt_explains=fit.get("tilt_explains"), rms_mm=fit["rms_mm"],
                              spots=spots, source=source, at=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.backend.state_dir.mkdir(parents=True, exist_ok=True)
        self._table_file().write_text(json.dumps(self.table_fix))
        return self.table_fix

    def table_error_mm(self, board_mm):
        """How far above the real table this arm believes its fingertip is when it touches the table at
        this board x, y (table_survey's plane). 0 without a saved correction."""
        if not self.table_fix:
            return 0.0
        a, b, c = self.table_fix["coef"]
        x, y = float(board_mm[0]), float(board_mm[1])
        touched = [spot["contact_board_mm"] for spot in self.table_fix.get("spots", []) if "contact_board_mm" in spot]
        if touched:                              # no extrapolating a tilted plane far past where it was measured
            xs, ys = [t[0] for t in touched], [t[1] for t in touched]
            x = min(max(x, min(xs) - TABLE_FIX_MARGIN_MM), max(xs) + TABLE_FIX_MARGIN_MM)
            y = min(max(y, min(ys) - TABLE_FIX_MARGIN_MM), max(ys) + TABLE_FIX_MARGIN_MM)
        return float(a + b * x + c * y)

    def read(self):
        values = self.robot.bus.sync_read("Present_Position", num_retry=2)
        q = {j: float(values[j]) for j in ALL}
        self._telemetry(q)
        return q

    def _telemetry(self, q):
        """For trial recordings (eval.recorder, eval.video): joint and jaw readings, at most 10 a second
        per arm, to the file BENCH_TELEMETRY names. Off unless a recorded trial sets it."""
        path = os.environ.get("BENCH_TELEMETRY")
        now = time.time()
        if not path or now - getattr(self, "_told", 0.0) < TELEMETRY_S:
            return
        self._told = now
        goal = self.goal or {}
        with open(path, "a") as f:
            f.write(json.dumps(dict(t=round(now, 3), hand=self.hand, q={j: round(v, 1) for j, v in q.items()},
                                    goal={j: round(float(v), 1) for j, v in goal.items()},
                                    holding=self.holding)) + "\n")

    def _telemetry_goal(self):
        """While a move is on its way no joint reading is taken, so recordings had gaps there (27 readings in
        a 46-second dance, 2026-12-29). This logs the commanded goal instead, at the same pace and to the
        same file; it reads nothing from the motors."""
        path = os.environ.get("BENCH_TELEMETRY")
        now = time.time()
        if not path or self.goal is None or now - getattr(self, "_told", 0.0) < TELEMETRY_S:
            return
        self._told = now
        with open(path, "a") as f:
            f.write(json.dumps(dict(t=round(now, 3), hand=self.hand,
                                    goal={j: round(float(v), 1) for j, v in self.goal.items()},
                                    holding=self.holding)) + "\n")

    def torque_on(self):
        values = self.robot.bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
        return all(int(v) == 1 for v in values.values())

    def limits(self):
        if self._limits is None:
            self._limits = {j: self.first.joint_limits(self.robot, j) for j in ALL}
        return self._limits

    def is_folded(self):
        q = self.read()
        return all(abs(q[j] - v) <= self.wave.DOWN_WINDOW for j, v in self.wave.FOLDED.items() if j != "wrist_flex")

    # -- points: the fingertip estimate is the tool point lowered by tip_below_tool_mm ----------
    def tool_board_mm(self, q=None):
        q = self.read() if q is None else q
        return self.frames.to_board_mm(tool_pose([q[j] for j in ARM])[0])

    def tip_board_mm(self, q=None):
        believed = self.tool_board_mm(q) + self.tip_below_tool_mm * self.frames.down_in_board
        return believed + self.table_error_mm(believed) * self.frames.down_in_board

    def jaw_axis_board(self, q=None):
        """Unit board vector, flat on the table, from the fixed jaw toward the moving jaw. The tool point
        is the fixed jaw's tip, so a gripped thing's centre sits about half its width along this axis."""
        q = self.read() if q is None else q
        _, rot = tool_frame([q[j] for j in ARM])
        axis = self.frames.board_from_base[:3, :3] @ (rot @ CLOSING)
        axis = axis - (axis @ self.frames.down_in_board) * self.frames.down_in_board
        return axis / max(np.linalg.norm(axis), 1e-9)

    def finger_board(self, q=None):
        """Unit board vector the fingers point along now."""
        q = self.read() if q is None else q
        return self.frames.board_from_base[:3, :3] @ tool_pose([q[j] for j in ARM])[1]

    def hand_rotation_board(self, q=None):
        """The gripper link's rotation in the board frame: board = R @ gripper-frame vector."""
        q = self.read() if q is None else q
        _, rot = tool_frame([q[j] for j in ARM])
        return self.frames.board_from_base[:3, :3] @ rot

    def jaw_across_deg(self, q=None):
        """Which way the moving jaw opens, from the fixed jaw, as a table-frame angle in [0, 360).
        The jaws close along this line; the open moving jaw swings out on this side."""
        return table_angle(self.jaw_axis_board(q))

    def roll_for(self, tip_board_mm, across_deg, *, max_tilt_deg=DEFAULT_TILT_DEG):
        """The wrist roll that makes the moving jaw open toward across_deg (table frame) at that point."""
        want = float(across_deg) % 360
        q, _, _ = self.solve(tip_board_mm, max_tilt_deg=max_tilt_deg)
        low, high = self.limits()["wrist_roll"]
        low, high = low + LIMIT_MARGIN_DEG, high - LIMIT_MARGIN_DEG
        best = None
        for step in range(-72, 72):
            roll = q["wrist_roll"] + 5.0 * step
            if not low <= roll <= high:
                continue
            miss = abs(((want - self.jaw_across_deg({**q, "wrist_roll": roll}) + 180) % 360) - 180)
            score = miss + 0.01 * abs(roll - self.goal["wrist_roll"])
            if best is None or score < best[0]:
                best = (score, roll)
        roll = best[1]
        for _ in range(3):   # refine to the degree
            miss = ((want - self.jaw_across_deg({**q, "wrist_roll": roll}) + 180) % 360) - 180
            plus = ((want - self.jaw_across_deg({**q, "wrist_roll": roll + 1}) + 180) % 360) - 180
            slope = plus - miss
            if abs(slope) > 1e-6:
                roll = float(np.clip(roll - miss / slope, low, high))
        return roll

    def _tool_target(self, tip_board_mm):
        tip = np.asarray(tip_board_mm, float)
        believed = tip - self.table_error_mm(tip) * self.frames.down_in_board
        return believed - self.tip_below_tool_mm * self.frames.down_in_board

    # -- power ----------------------------------------------------------------------------
    def power_on(self, *, check=True):
        """Carry on if the motors are already holding; otherwise switch on from the folded pose."""
        self.wave.BODY_SPEED = int(min(3000, self.speed * 1.6 / 0.0879))
        if self.torque_on():
            saved = json.loads(self._state_file().read_text()) if self._state_file().exists() else {}
            goal = self.robot.bus.sync_read("Goal_Position", num_retry=2)
            self.bias = {j: float(v) for j, v in (saved.get("bias") or {j: 0.0 for j in ARM}).items()}
            self.goal = {j: float(goal[j]) - (self.bias.get(j, 0.0) if j in ARM else 0.0) for j in ALL}
            self.start = saved.get("folded") or {**self.read(), **self.wave.FOLDED, "shoulder_pan": 0.0, "wrist_roll": 0.0}
            self.holding = bool(saved.get("holding", False))
            self.grip_offset_mm = float(saved.get("grip_offset_mm", 0.0))
            self.held_at = saved.get("held_at")
            self.held_by = saved.get("held_by", "jaw")
            self.motors_on = self.continued = True
            self.wave.limit_speed(self.robot, True)
            return
        start = self.read()
        for joint, folded in self.wave.FOLDED.items():
            if abs(start[joint] - folded) > self.wave.FOLDED_WINDOW[joint]:
                raise RuntimeError(f"The {self.hand} arm's motors are off and it is not folded: {joint} reads "
                                   f"{start[joint]:.1f}, not near {folded:.0f}. Fold it by hand first. Nothing moved.")
        self.wave.zero_turn_counts(self.robot)
        self.motors_on = True
        self.robot.bus.sync_write("Goal_Position", {j: start[j] for j in ALL})
        self.wave.limit_speed(self.robot, True)
        self.wave.switch_on(self.robot)
        if check:
            self.wave.check_joints(self.robot, start)
        self.start = self.read()
        self.goal = dict(self.start)
        self.bias = {j: 0.0 for j in ARM}
        self._save_state()

    # -- motion ---------------------------------------------------------------------------
    def command(self):
        return {j: self.goal[j] + (self.bias[j] if j in ARM else 0.0) for j in ALL}

    def _send(self):
        self.robot.send_action({f"{j}.pos": v for j, v in self.command().items()})

    def clip(self, target):
        limits = self.limits()
        return {j: float(np.clip(v, limits[j][0] + LIMIT_MARGIN_DEG, limits[j][1] - LIMIT_MARGIN_DEG))
                for j, v in target.items()}

    @contextmanager
    def speed_as(self, deg_s):
        old = self.step
        if deg_s:
            self.step = float(deg_s) * TICK_S
        try:
            yield
        finally:
            self.step = old

    def check_clear(self, target):
        """Refuse, before moving, a move whose path brings this arm too close to the other arm (its live,
        saved or folded pose) or, with the body model, the tower. Stick rule: this wrist and hand within
        KEEP_OUT_MM of the other arm's links. Body model (BODY_MARGIN_MM set): any part of this arm, its wrist
        camera included, within BODY_MARGIN_MM of the other arm or the tower, surface to surface. A move that
        starts closer than that may still move away."""
        if not self.others or self.goal is None:
            return
        start = np.array([self.goal[j] for j in ARM])
        goal = {**self.goal, **target}
        end = np.array([goal.get(j, self.goal[j]) for j in ARM])
        others = self.others()
        if BODY_MARGIN_MM is not None:
            static = [body_model.arm_body(o, [q.get(j, 0.0) for j in ARM], q.get("gripper"))
                      for o, q in others.items()] + [body_model.tower_body()]
            grip = _grip_path(self.goal.get("gripper"), goal.get("gripper"))

            def worst(k):
                mine = body_model.arm_body(self.hand, start + k * (end - start), grip(k))
                return _worst([(mine, s) for s in static], lambda pa, pb: BODY_MARGIN_MM)

            before = worst(0.0)
            for k in _path_fractions(start, end):
                c = worst(k)
                if c["gap_mm"] < c["need_mm"] and c["gap_mm"] < before["gap_mm"] - 1.0:
                    raise Blocked(f"Not moved: this path brings the {c['a']} within {max(c['gap_mm'], 0):.0f} mm of "
                                  f"the {c['b']} (clearance {c['need_mm']:.0f} mm). {_body_hint(c)}")
            return
        for k in np.linspace(0.25, 1.0, 4):
            mine = arm_points_board(self.hand, start + k * (end - start))[-3:]     # wrist bend, wrist roll, tool point
            samples = np.vstack([mine[i] + f * (mine[i + 1] - mine[i]) for i in range(len(mine) - 1)
                                 for f in np.linspace(0, 1, 5)])
            for other, q in others.items():
                gap = _segment_distance(samples, arm_points_board(other, [q.get(j, 0.0) for j in ARM]))
                if gap < KEEP_OUT_MM:
                    raise Blocked(f"Not moved: this path brings the {self.hand} wrist within {gap:.0f} mm of the {other} "
                                  f"arm (keep-out {KEEP_OUT_MM:.0f} mm). Choose a point farther from it, or move or fold "
                                  f"the {other} arm first.")

    def move(self, target, *, step=None, timeout_s=SETTLE_S):
        """Walk the named joints to target together. Returns (arrived, joints still off by more than 2 deg)."""
        self.check_clear(target)
        move_together([(self, target)], step=step)
        arrived, off = self.settle(timeout_s)
        if not arrived:      # do not keep straining against whatever stopped the arm
            self.hold_here()
        return arrived, off

    def settle(self, timeout_s=SETTLE_S, *, integrate=True):
        """Wait for the joints to reach the goal, growing each short joint's load offset as needed."""
        deadline = CLOCK.monotonic() + timeout_s
        while True:
            q = self.read()
            error = {j: self.goal[j] - q[j] for j in ARM}
            off = {j: round(-e, 1) for j, e in error.items() if abs(e) > ARRIVED_DEG}
            if all(abs(e) <= SETTLED_DEG for e in error.values()) or CLOCK.monotonic() > deadline:
                return not off, off
            if integrate:
                for j, e in error.items():
                    if abs(e) > 0.7:
                        self.bias[j] = float(np.clip(self.bias[j] + BIAS_GAIN * e, -BIAS_MAX_DEG, BIAS_MAX_DEG))
            self._send()
            CLOCK.sleep(TICK_S)

    def hold_here(self):
        """Stop where the arm is and find the offset that holds it there."""
        q = self.read()
        self.goal = {j: q[j] for j in ALL}
        if self.holding:
            self.goal["gripper"] = max(0.0, q["gripper"] - SQUEEZE)
        for j in ARM:
            self.bias[j] *= 0.5
        self._send()
        return self.settle(1.5)

    hold = hold_here

    def raise_up(self):
        """From folded: the way up is clear along arm_wave's raised pose."""
        if self.is_folded():
            self.move(dict(self.wave.RAISED))

    def fold(self):
        """Lift clear, raise, turn back to the starting pan and fold. The motors go off on exit."""
        if self.holding:
            self.open(60)
        if not self.is_folded():
            try:
                here = self.tool_board_mm()
                self.straight_tool(here, here - 60 * self.frames.down_in_board, max_tilt_deg=80)
            except (Unreachable, Blocked):
                self.hold_here()
            q = self.read()
            for target in ({**self.wave.RAISED, "shoulder_pan": q["shoulder_pan"], "wrist_roll": self.start["wrist_roll"]},
                           {"shoulder_pan": self.start["shoulder_pan"]}):
                arrived, off = self.move(target)
                if not arrived:
                    raise Blocked(f"Folding stopped short: joints off by {off}.")
        arrived, off = self.move({j: self.start[j] for j in ARM})
        self.set_gripper(0.0)             # stow with the jaw shut, ready for the next run
        self.bias = {j: 0.0 for j in ARM}
        self.stay = False
        return arrived

    def solve(self, tip_board_mm, *, roll_deg=None, max_tilt_deg=DEFAULT_TILT_DEG, seed_only=False, lean=None,
              seed=None):
        """lean: joint angles (a dict) whose finger lean to keep instead of pointing down (see solve_reach).
        seed: joint angles (a dict) to search from instead of the arm's goal, to plan a path before moving."""
        seed = self.goal if seed is None else seed
        roll = seed["wrist_roll"] if roll_deg is None else float(roll_deg)
        q, error_mm, tilt = solve_reach(self.frames.to_base_m(self._tool_target(tip_board_mm)), self.frames.down,
                                        roll_deg=roll, seed_deg=[seed[j] for j in ARM], limits_deg=self.limits(),
                                        max_tilt_deg=max_tilt_deg, seed_only=seed_only,
                                        lean_deg=None if lean is None else [lean[j] for j in ARM])
        return dict(zip(ARM, q)), error_mm, tilt

    def facts(self, arrived, off, error_mm, tilt, target=None):
        tip = self.tip_board_mm()
        out = dict(arrived=arrived, off_deg=off, ik_error_mm=round(error_mm, 1), tilt_deg=round(tilt, 1),
                   tip_board_mm=np.round(tip, 1).tolist(), jaw_across_deg=round(self.jaw_across_deg(), 1))
        if target is not None:
            out["tip_error_mm"] = round(float(np.linalg.norm(tip - np.asarray(target, float))), 1)
        return out

    def reach(self, tip_board_mm, *, roll_deg=None, max_tilt_deg=DEFAULT_TILT_DEG, seed_only=False, lean=None):
        """Move the fingertips to a board point, fingers as near to down (or to lean) as possible."""
        target, error_mm, tilt = self.solve(tip_board_mm, roll_deg=roll_deg, max_tilt_deg=max_tilt_deg,
                                            seed_only=seed_only, lean=lean)
        arrived, off = self.move(target)
        return self.facts(arrived, off, error_mm, tilt, tip_board_mm)

    def straight(self, board_from, board_to, *, leg_mm=15.0, roll_deg=None, max_tilt_deg=DEFAULT_TILT_DEG, lean=None):
        """A straight fingertip line in short legs, each solved from the last (no branch jumps).
        Stops at the first leg that does not arrive."""
        a, b = np.asarray(board_from, float), np.asarray(board_to, float)
        legs = max(1, math.ceil(np.linalg.norm(b - a) / leg_mm))
        facts = None
        for k in range(1, legs + 1):
            facts = self.reach(a + (b - a) * k / legs, roll_deg=roll_deg, max_tilt_deg=max_tilt_deg, seed_only=True,
                               lean=lean)
            if not facts["arrived"]:
                break
        return facts

    def straight_tool(self, tool_from, tool_to, **kw):
        shift = self.tip_below_tool_mm * self.frames.down_in_board
        facts = self.straight(np.asarray(tool_from) + shift, np.asarray(tool_to) + shift, **kw)
        if not facts["arrived"]:
            raise Blocked(f"Stopped short: joints off by {facts['off_deg']}.")
        return facts

    def descend_until_contact(self, *, max_mm=150.0, fast_mm=0.0, step_mm=3.0, lag_mm=4.0, back_mm=2.0,
                              dwell_s=0.25, roll_deg=None, max_tilt_deg=DEFAULT_TILT_DEG):
        """Go straight down in small steps until the fingertips are held back on two of the last three steps
        (they touched something; the first step does not count, as the arm may still be settling from the move
        before). Returns facts with contact (bool) and the contact point.

        2026-12-15, real right arm, a pinch beside a snack bag: the load offsets grew on every step (they must,
        or these P-only servos do not follow small steps; twin: 1 mm gained per 3 mm step without them). The
        shoulder's reached its 20-degree cap, and on touching the table one surge of that push shoved the joints
        on and reset a count that needed two held steps in a row, so contact was never reported. The descent then
        ended pressed at its deepest goal with the full push, until the shoulder servo cut out on overcurrent.

        Held back means one of:
        - the step gained almost nothing and the lag is over lag_mm (a hard stop);
        - the lag is over HELD_LAG_MM and has grown that much above the least seen in this descent (never
          counting below zero: an arm that starts ahead of its goal is not held back while the goal catches up),
          and the step gained less than HELD_STEP of the descent's usual pace (median step so far, each counted
          at most a full step, so an arm that overshot does not make ordinary steps look slow): a springy
          contact, where the joints still creep. Against the usual pace, not the step length: steady trailing
          in free air is not contact.

        After a held-back step the next step's settle grows no load offset (2026-12-15 traces: one surge of that
        push after the first held step shoved the hand on 4.5-6.5 mm and took the shoulder past 2 A). The contact
        point is where the fingertips are when contact is declared (taking the first held step instead saved a left
        fingertip 13.6 mm wrong on 2026-12-15: that step was a friction stall in free air).
        Backstop: any arm joint drawing more than DESCENT_LIMIT_MA ends the descent at once as contact
        (stopped_by "current"; otherwise "touch").

        Touched or not, the descent ends back_mm above where the fingertips are, with the load offsets it started
        with: never pressing toward its deepest goal. held_back_mm says how far the lag had grown; after a
        range that ran out, a large value means it touched right at the end.
        fast_mm: go this far straight down first, without feeling (only through space known to be clear).
        touch: what was felt, in one plain line (for the run-time model).
        While feeling (not during fast_mm), the shoulder lift and elbow servos are capped at DESCENT_TORQUE_LIMIT
        (per mille) of their maximum torque (the owner, 2026-12-15): however much load offset builds up, they cannot press harder,
        so the lag that signals contact shows up. The cap stays on through the ease-off, then is put back.
        peak_current_ma: each joint's highest servo current during the descent (data for a current limit).
        trace: one row per step (time, depth, lag, progress, held, joints, load offsets, and each joint's current
        just after the step's move and again after it settled), so contact can be studied in the current
        (2026-12-15, the owner: record the whole trace before choosing a current limit)."""
        down = self.frames.down_in_board
        start = self.tip_board_mm(self.goal)
        bias0 = dict(self.bias)
        fast_mm = float(np.clip(fast_mm, 0.0, max_mm))
        if fast_mm > 0:
            self.straight(start, start + fast_mm * down, roll_deg=roll_deg, max_tilt_deg=max_tilt_deg)
            max_mm -= fast_mm
        with self.torque_capped(CAPPED_JOINTS, DESCENT_TORQUE_LIMIT) as capped:
            facts = self._feel_down(start, bias0, max_mm, step_mm, lag_mm, back_mm, dwell_s, roll_deg, max_tilt_deg)
        facts["torque_limit"] = capped                 # what the shoulder and elbow were capped at (None: not capped)
        return facts

    def _feel_down(self, start, bias0, max_mm, step_mm, lag_mm, back_mm, dwell_s, roll_deg, max_tilt_deg):
        """descend_until_contact's feeling part, from where the hand is now (the torque cap already on)."""
        down = self.frames.down_in_board
        feel_from = self.tip_board_mm(self.goal)
        previous = self.tip_board_mm()
        tip, lag, least, rise = previous, 0.0, None, 0.0
        peak, paces, flags, trace = {}, [], [], []
        t0 = CLOCK.monotonic()
        steps = max(1, math.ceil(max_mm / step_mm))
        for k in range(1, steps + 1):
            target = feel_from + k * step_mm * down
            q, error_mm, tilt = self.solve(target, roll_deg=roll_deg, max_tilt_deg=max_tilt_deg, seed_only=True)
            move_together([(self, q)], step=max(self.step, 4.0))
            moving_ma = self.currents_ma() or {}
            over = self._over_limit(moving_ma)
            if not over:
                self.settle(dwell_s, integrate=not (flags and flags[-1]))   # no surge after a held step
            joints = self.read()
            tip = self.tip_board_mm(joints)
            progress = float((tip - previous) @ down)
            lag = float((target - tip) @ down)
            previous = tip
            least = lag if least is None else min(least, lag)
            rise = lag - max(least, 0.0)
            settled_ma = {} if over else (self.currents_ma() or {})
            over = over or self._over_limit(settled_ma)
            for joint, ma in [*moving_ma.items(), *settled_ma.items()]:
                peak[joint] = max(peak.get(joint, 0.0), ma)
            pace = float(np.median(paces)) if len(paces) >= 3 else step_mm
            paces.append(min(progress, step_mm))          # an overshoot must not make ordinary steps look slow
            stopped = progress < 0.3 * step_mm and lag > lag_mm
            held = progress < HELD_STEP * pace and lag > HELD_LAG_MM and rise > HELD_LAG_MM
            flags.append(k > 1 and (stopped or held))     # the first step still carries the last move's settling
            trace.append(dict(t_s=round(CLOCK.monotonic() - t0, 3), step=k,
                              depth_mm=round(float((tip - start) @ down), 1), lag_mm=round(lag, 2),
                              progress_mm=round(progress, 2), rise_mm=round(rise, 2), stopped=stopped, held=held,
                              joints={j: round(v, 2) for j, v in joints.items()},
                              load_offset_deg={j: round(v, 2) for j, v in self.bias.items()},
                              moving_ma=moving_ma, settled_ma=settled_ma, over_limit=over))
            if over or sum(flags[-3:]) >= 2:
                touched = tip       # not the first held step: on 2026-12-15 a friction stall in free air was one
                self._ease_off(tip - back_mm * down, bias0, roll_deg, max_tilt_deg)
                how = "current limit" if over else "touch"
                depth = float((touched - start) @ down)
                up = max(FEEL_JOINTS, key=lambda j: peak.get(j, 0.0))
                return dict(contact=True, stopped_by=how, contact_board_mm=np.round(touched, 1).tolist(),
                            travelled_mm=round(depth, 1), lag_mm=round(lag, 1),
                            held_back_mm=round(rise, 1), peak_current_ma=peak, trace=trace,
                            touch=(f"Touched after {depth:.0f} mm ({how}): held back {rise:.1f} mm; "
                                   f"{PART_WORDS[up]} current peaked at {peak.get(up, 0.0):.0f} mA."),
                            tip_board_mm=np.round(self.tip_board_mm(), 1).tolist())
        self._ease_off(tip - back_mm * down, bias0, roll_deg, max_tilt_deg)
        depth = float((tip - start) @ down)
        top = max(FEEL_JOINTS, key=lambda j: peak.get(j, 0.0))
        return dict(contact=False, travelled_mm=round(depth, 1), lag_mm=round(lag, 1),
                    held_back_mm=round(rise, 1), peak_current_ma=peak, trace=trace,
                    touch=(f"No touch in {depth:.0f} mm: held back {rise:.1f} mm at the end; "
                           f"{PART_WORDS[top]} current peaked at {peak.get(top, 0.0):.0f} mA."),
                    tip_board_mm=np.round(self.tip_board_mm(), 1).tolist())

    @staticmethod
    def _over_limit(currents_ma):
        """The arm joints drawing more than DESCENT_LIMIT_MA (a dict, empty when none)."""
        return {j: ma for j, ma in (currents_ma or {}).items() if j in ARM and ma > DESCENT_LIMIT_MA}

    def _ease_off(self, point, bias, roll_deg, max_tilt_deg):
        """End a descent at point (just above where the fingertips are), starting again from the load offsets
        it began with, so the hand does not keep pushing toward its deepest goal. Settling there may grow the
        offsets again, but only toward a goal above the fingertips."""
        self.bias = dict(bias)
        q, _, _ = self.solve(point, roll_deg=roll_deg, max_tilt_deg=max_tilt_deg, seed_only=True)
        move_together([(self, q)])
        self.settle(1.0)

    # -- wrist and jaw ----------------------------------------------------------------------
    def turn_wrist(self, roll_deg):
        arrived, off = self.move(self.clip({"wrist_roll": float(roll_deg)}))
        return dict(arrived=arrived, off_deg=off, wrist_roll=round(self.read()["wrist_roll"], 1),
                    jaw_across_deg=round(self.jaw_across_deg(), 1))

    def set_gripper(self, value):
        """Move the jaw and wait until it stops. settle() watches only the arm joints, so without the
        wait fold switched the motors off mid-close (2026-12-13: a left jaw left at 14.2) and open
        reported a jaw still on its way (24.5 for 45)."""
        self.holding = False
        self.move(self.clip({"gripper": float(value)}), step=6.0, timeout_s=1.0)
        return round(self._jaw_stopped(), 1)

    def open(self, value=80.0):
        return self.set_gripper(value)

    def _jaw_stopped(self, timeout_s=2.0):
        """Wait until the jaw stops moving (three readings in a row within 0.15) and return its reading."""
        CLOCK.sleep(0.2)
        last, still = self.read()["gripper"], 0
        deadline = CLOCK.monotonic() + timeout_s
        while still < 3 and CLOCK.monotonic() < deadline:
            CLOCK.sleep(0.1)
            now = self.read()["gripper"]
            still = still + 1 if abs(now - last) < 0.15 else 0
            last = now
        return last

    def close(self, *, soft=False):
        """Close until the jaw stops. Returns (holding, gripper reading); holding includes an
        unconfirmed hold (see grip()). soft: the run-time model says the thing is soft, so a close
        as far as on nothing counts as an unconfirmed hold (held_by "soft"), not as a miss."""
        move_together([(self, {"gripper": 0.0})], step=6.0)
        reading = self._jaw_stopped()
        verdict = self._verdict(reading, 0.0, (self.currents_ma() or {}).get("gripper"))
        self.holding = verdict in ("holding", "unconfirmed") or bool(soft)
        self.held_by = "soft" if soft and verdict != "holding" else "jaw"
        self.held_at = reading if self.holding else None
        self.goal["gripper"] = max(0.0, reading - SQUEEZE) if self.holding else 0.0
        self._send()
        return self.holding, round(reading, 1)

    # -- measured holding -------------------------------------------------------------------
    def currents_ma(self):
        """Each servo's current (mA, magnitude), or None where the bus cannot read it."""
        try:
            raw = self.robot.bus.sync_read("Present_Current", normalize=False, num_retry=1)
        except Exception:  # noqa: BLE001 - an optional reading; holding falls back to position
            return None
        return {j: round((int(v) & 0x7FFF) * CURRENT_MA, 1) for j, v in raw.items()}

    def empty_reading(self):
        return float(self.empty_grip["reading"]) if self.empty_grip else EMPTY_DEFAULT

    def measure_empty_grip(self):
        """Close the empty jaw and record where it stops and the current it draws there: this
        session's 'nothing held' reading, which every holding check compares against. Readings below it
        also count as empty: on the real arms (2026-12-13) a jaw that lost a squeezed thing drove on to
        0.6-0.7, while closing from open on nothing stopped at 2.4-3.0, the case a grasp meets."""
        if self.holding:
            raise ValueError(f"The {self.hand} hand is holding something. Put it down and open the jaw first.")
        # Close from open, as a grasp does: on 2026-12-13 a jaw closed from already shut stuck at 2.36,
        # while the same jaw closing from open went to 0.6.
        move_together([(self, {"gripper": 30.0})], step=6.0)
        self._jaw_stopped()
        move_together([(self, {"gripper": 0.0})], step=6.0)
        reading = self._jaw_stopped()
        if reading > CLOSED_EMPTY:
            raise ValueError(f"The {self.hand} jaw stopped at {reading:.1f}, not near closed (below {CLOSED_EMPTY}): "
                             "something is between the jaws. Open it and clear it first.")
        return self._record_empty(reading, "empty_close")

    def _record_empty(self, reading, how):
        current = (self.currents_ma() or {}).get("gripper")
        self.empty_grip = dict(reading=round(reading, 2), current_ma=current, stamp=time.time(), how=how,
                               at=time.strftime("%Y-%m-%d %H:%M:%S"), source=self.backend.name)
        self.backend.state_dir.mkdir(parents=True, exist_ok=True)
        self._grip_file().write_text(json.dumps(self.empty_grip))
        return dict(self.empty_grip)

    def _verdict(self, reading, goal, current_ma=None):
        empty = self.empty_reading()
        if reading - empty <= EMPTY_MARGIN:
            return "empty"
        if goal > empty + EMPTY_MARGIN and reading - goal < PUSHING:
            return "open"                       # the jaw sits where it was sent: nothing holds it there
        if reading - empty >= HELD_MARGIN or self._squeezing(current_ma):
            return "holding"                    # well above the empty close, or thin but the jaw works hard on it
        return "unconfirmed"

    def _squeezing(self, current_ma):
        empty_ma = (self.empty_grip or {}).get("current_ma")
        if current_ma is None or empty_ma is None:
            return False
        return current_ma >= max(2.0 * empty_ma, empty_ma + SQUEEZE_MA)

    def grip(self):
        """Measure the jaw now. verdict: holding (stopped clearly above its empty close and pushing),
        unconfirmed (stopped just above the empty close: a soft or thin thing squashed nearly flat, or
        nothing), empty (closed as far as on nothing), open (at its goal, nothing holds it)."""
        reading = self.read()["gripper"]
        goal = self.goal["gripper"] if self.goal else reading
        current = (self.currents_ma() or {}).get("gripper")
        empty = self.empty_reading()
        return dict(verdict=self._verdict(reading, goal, current), held_by=self.held_by if self.holding else None,
                    gripper=round(reading, 1),
                    gap_mm=round(gap_for_gripper(reading), 1), empty_close_at=round(empty, 1),
                    above_empty=round(reading - empty, 1), pushing=round(reading - goal, 1),
                    closed_since_grip=None if self.held_at is None else round(float(self.held_at) - reading, 1),
                    current_ma=current, empty_current_ma=(self.empty_grip or {}).get("current_ma"),
                    empty_close=("measured " + self.empty_grip["at"]) if self.empty_grip else
                    f"not measured this session (assumed {EMPTY_DEFAULT})")

    def still_holding(self, grip=None):
        """Measured: the jaw is still stopped on something and has not closed much past where it first
        gripped. A two-hand hold and a soft hold (the jaw closed as on nothing) cannot be read from the
        jaw, so they are not checked here: look at the wrist camera."""
        if not self.holding:
            return False
        if self.held_by in ("two_hand", "soft"):
            return True
        grip = grip or self.grip()
        if grip["verdict"] in ("empty", "open"):
            return False
        return grip["closed_since_grip"] is None or grip["closed_since_grip"] <= SLIPPED

    def jaw_gap_mm(self):
        return round(gap_for_gripper(self.read()["gripper"]), 1)

    def sense(self):
        q = self.read()
        grip = self.grip()
        return dict(joints={k: round(v, 1) for k, v in q.items()},
                    load_offset_deg={k: round(v, 1) for k, v in self.bias.items()},
                    lag_deg={j: round(self.goal[j] - q[j], 1) for j in ARM},
                    holding=self.still_holding(grip), grip=grip, gripper=round(q["gripper"], 1),
                    currents_ma=self.currents_ma(),
                    tip_board_mm=np.round(self.tip_board_mm(q), 1).tolist(),
                    tip_below_tool_mm=self.tip_below_tool_mm,
                    table_fix=None if not self.table_fix else {k: self.table_fix[k] for k in
                                                               ("offset_mm", "tilt_deg", "rms_mm", "at")},
                    extra=self.backend.extra(self.robot))


def _along(points, per_segment=5):
    """Points along a polyline's segments."""
    return np.vstack([points[i] + f * (points[i + 1] - points[i]) for i in range(len(points) - 1)
                      for f in np.linspace(0, 1, per_segment)])


def _path_fractions(start, end, least=4, most=16):
    """Fractions of a joint path to check: one pose per BODY_STEP_DEG of the largest joint travel."""
    span = float(np.max(np.abs(np.asarray(end, float) - np.asarray(start, float))))
    n = int(np.clip(np.ceil(span / BODY_STEP_DEG), least, most))
    return np.linspace(1.0 / n, 1.0, n)


def _grip_path(begin, end):
    if begin is None or end is None:
        return lambda k: end if begin is None else begin
    return lambda k: float(begin) + k * (float(end) - float(begin))


def _worst(pairs_of_bodies, allowed):
    """The pair of parts with the least spare room over several (body, body) pairs."""
    best = None
    for A, B in pairs_of_bodies:
        c = body_model.closest(A, B, allowed)
        if c and (best is None or c["gap_mm"] - c["need_mm"] < best["gap_mm"] - best["need_mm"]):
            best = c
    return best


def _body_hint(c):
    if "wrist camera" in c["a"] + c["b"]:
        return ("The wrist camera sits about 70 mm out on the back of the hand and turns with wrist roll: roll the "
                "wrist so it faces away (for a grasp, across_deg + 180 closes along the same line with the camera on "
                "the other side), choose a point farther away, or move or fold the other arm first.")
    return "Choose a point farther away, or move or fold the other arm first."


def check_pair_clear(pairs, hand_gap_mm=None):
    """Refuse, before moving, two arms moving together whose paths bring them too close to each other,
    checked at matching points along both paths (they move in step).
    Stick rule: the arms within KEEP_OUT_MM of each other; hand_gap_mm (holds between the hands): the two
    hands themselves (wrist roll to tool point) may come this close.
    Body model (BODY_MARGIN_MM set): every part keeps BODY_MARGIN_MM from the other arm and from the tower,
    surface to surface; in a hold (hand_gap_mm given) the two hands' jaws may come within HOLD_JAW_GAP_MM.
    A move that starts closer than that may still move apart."""
    if len(pairs) != 2:
        return
    (a, ta), (b, tb) = pairs
    if a.goal is None or b.goal is None or a.hand == b.hand:
        return

    def ends(arm, target):
        start = np.array([arm.goal[j] for j in ARM])
        return start, np.array([{**arm.goal, **target}.get(j, arm.goal[j]) for j in ARM])

    (sa, ea), (sb, eb) = ends(a, ta), ends(b, tb)
    if BODY_MARGIN_MM is not None:
        tower = body_model.tower_body()
        grip_a = _grip_path(a.goal.get("gripper"), {**a.goal, **ta}.get("gripper"))
        grip_b = _grip_path(b.goal.get("gripper"), {**b.goal, **tb}.get("gripper"))

        def allowed(pa, pb):
            if hand_gap_mm is not None and pa in body_model.JAWS and pb in body_model.JAWS:
                return HOLD_JAW_GAP_MM
            return BODY_MARGIN_MM

        def worst(k):
            A = body_model.arm_body(a.hand, sa + k * (ea - sa), grip_a(k))
            B = body_model.arm_body(b.hand, sb + k * (eb - sb), grip_b(k))
            return _worst([(A, B), (A, tower), (B, tower)],
                          lambda pa, pb: allowed(pa, pb) if pb not in ("pole", "head") else BODY_MARGIN_MM)

        before = worst(0.0)
        travel = np.concatenate([sa, sb]), np.concatenate([ea, eb])
        for k in _path_fractions(*travel):
            c = worst(k)
            if c["gap_mm"] < c["need_mm"] and c["gap_mm"] < before["gap_mm"] - 1.0:
                raise Blocked(f"Not moved: moving together would bring the {c['a']} within {max(c['gap_mm'], 0):.0f} mm "
                              f"of the {c['b']} (clearance {c['need_mm']:.0f} mm). Move one arm at a time, or choose "
                              f"points farther apart. {_body_hint(c)}")
        return
    limit_hands = KEEP_OUT_MM if hand_gap_mm is None else float(hand_gap_mm)
    for k in np.linspace(0.2, 1.0, 5):
        pa, pb = arm_points_board(a.hand, sa + k * (ea - sa)), arm_points_board(b.hand, sb + k * (eb - sb))
        body = min(_segment_distance(_along(pa), pb[:-2]), _segment_distance(_along(pb), pa[:-2]))
        hands = _segment_distance(_along(pa[-3:]), pb[-3:])
        if body < KEEP_OUT_MM or hands < limit_hands:
            what = (f"the arms within {body:.0f} mm of each other (keep-out {KEEP_OUT_MM:.0f} mm)" if body < KEEP_OUT_MM
                    else f"the hands within {hands:.0f} mm of each other (limit {limit_hands:.0f} mm)")
            raise Blocked(f"Not moved: moving together would bring {what}. Move one arm at a time, or choose points "
                          "farther apart.")


def move_together(pairs, *, step=None, hand_gap_mm=None):
    """Interpolate several arms' goals in one loop, so both arms move at the same time. Two arms are first
    checked for clearance from each other along the way (check_pair_clear)."""
    pairs = [(arm, arm.clip(target)) for arm, target in pairs]
    check_pair_clear(pairs, hand_gap_mm)
    begins = [dict(arm.goal) for arm, _ in pairs]
    ticks = 1
    for (arm, target), begin in zip(pairs, begins):
        span = max((abs(target[j] - begin[j]) for j in target), default=0.0)
        ticks = max(ticks, math.ceil(span / (step or arm.step)))
    for k in range(1, ticks + 1):
        started = CLOCK.monotonic()
        for (arm, target), begin in zip(pairs, begins):
            for j, v in target.items():
                arm.goal[j] = begin[j] + (v - begin[j]) * k / ticks
            arm._send()
            arm._telemetry_goal()
        CLOCK.sleep(max(0.0, TICK_S - (CLOCK.monotonic() - started)))
