"""The code tool level: one station held for a whole trial, driven by the run-time model's own Python.

At the code level the model gets no skills. It writes its own tools in Python against a small interface,
`so101.py` in its trial folder (harness/so101_client.py): read the arms, move the joints or the fingertip, move
both arms together, open and close the jaw, take pictures, turn a tower pixel into a table point and back. Every
motion still goes through RealArm, so the joint limits, the speed cap, the body keep-out (the arms, their wrist
cameras and the tower) and the fault checks stay underneath: a refused motion comes back with its reason, and a
refusal before anything moved says so (status "refused").

This server owns the station for the trial, so a script can move many times without starting the arms each
time. The client writes requests into <trial>/code/ (the one place the agent's sandbox may write); the server
answers them in order and logs each to the trial's events.jsonl. Twin only, until the owner supervises the code
level's first use on the real arms.

  python -m harness.arm_server <trial folder>        # the launcher starts it; <trial>/code/stop ends it
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np

from harness import real_bench
from harness.real_bench import HANDS, Bench, Station, failure, plain, success
from motion import real_arm
from perception import tower

POLL_S = 0.003
MOTION = {"move_joints", "move_tip", "move_both", "jaw", "open_jaw", "close_jaw", "fold", "wait"}


class ArmServer:
    def __init__(self, folder):
        self.folder = Path(folder)
        info = json.loads((self.folder / "trial.json").read_text())
        if info["station"] != "twin":
            raise SystemExit("The code level runs on the twin only: it has not had a supervised first use on real arms.")
        self.max_calls = info.get("max_calls")
        self.inbox = self.folder / "code"
        self.inbox.mkdir(exist_ok=True)
        pictures = self.folder / "pictures"
        pictures.mkdir(exist_ok=True)
        args = argparse.Namespace(twin=True, scene=info["scene"], twin_state=str(self.folder / "twin"), fresh=False,
                                  max_step=real_arm.MAX_STEP_DEG)
        self.station = Station(args)
        self.cams = self.station.cameras(args)
        self.arms = {}
        others_of = real_bench._keep_out(self.arms, self.station.backend)
        for hand in HANDS:
            arm = self.station.arm(hand, 60.0)
            arm.__enter__()
            arm.others = others_of(hand)
            self.arms[hand] = arm
        self.bench = Bench(self.arms, self.cams, pictures, HANDS[0])
        self.calls = 0
        self.stopping = False

    # -- the operations ---------------------------------------------------------------------------------
    def _ready(self, hand):
        """An arm's first motion switches it on and raises it, as a bench run does."""
        if hand not in self.arms:
            raise ValueError(f"hand must be one of {list(HANDS)}, not {hand!r}.")
        arm = self.arms[hand]
        if not arm.motors_on:
            arm.power_on(check=True)
            arm.raise_up()
            if not arm.continued and arm.empty_grip is None:
                arm.measure_empty_grip()
        return arm

    def _arm_state(self, hand):
        arm = self.arms[hand]
        q = arm.read()
        tip = arm.tip_board_mm(q)
        return dict(motors_on=arm.motors_on, folded=arm.is_folded(), joints={k: round(v, 1) for k, v in q.items()},
                    tip=dict(x=round(float(tip[0]), 1), y=round(float(tip[1]), 1),
                             height=round(tower.height_above_table(tip), 1)),
                    tip_tower_px=self._pixel(tip),
                    jaw=dict(reading=round(q["gripper"], 1), gap_mm=round(real_arm.gap_for_gripper(q["gripper"]), 1)))

    @staticmethod
    def _pixel(board_mm):
        """The tower pixel of a board point, or None where the tower cannot see it."""
        uv = tower.project([board_mm])[0]
        return None if uv is None else [round(float(v)) for v in uv]

    @staticmethod
    def _point(x, y, height):
        """The board point height mm above the table, straight above board (x, y)."""
        return tower.above_table(tower.on_table(np.array([float(x), float(y), 0.0])), float(height))

    def _facts(self, facts):
        tip = np.asarray(facts.pop("tip_board_mm"), float)
        facts["tip"] = dict(x=round(float(tip[0]), 1), y=round(float(tip[1]), 1), height=round(tower.height_above_table(tip), 1))
        return facts

    def state(self):
        return success(**{hand: self._arm_state(hand) for hand in HANDS})

    def move_joints(self, hand, targets=None, by=None, speed=None):
        arm = self._ready(hand)
        with arm.speed_as(speed):
            return self.bench.joints(dict(hand=hand, targets=targets or {}, by=by or {}))

    def move_tip(self, hand, x, y, height, roll=None, max_tilt=60.0, speed=None):
        arm = self._ready(hand)
        with arm.speed_as(speed):
            facts = arm.reach(self._point(x, y, height), roll_deg=roll, max_tilt_deg=float(max_tilt))
        return success(**self._facts(facts))

    def move_both(self, left=None, right=None, speed=None):
        """Both arms in one simultaneous move; each side either {x, y, height[, roll, max_tilt]} or {joints}."""
        wanted = {hand: spec for hand, spec in (("left", left), ("right", right)) if spec}
        if len(wanted) != 2:
            raise ValueError("move_both needs a target for each hand (left= and right=).")
        plan = []
        for hand, spec in wanted.items():
            arm = self._ready(hand)
            if "joints" in spec:
                plan.append((arm, {j: float(v) for j, v in spec["joints"].items()}, None, 0.0, float("nan")))
            else:
                target = self._point(spec["x"], spec["y"], spec["height"])
                q, err, tilt = arm.solve(target, roll_deg=spec.get("roll"), max_tilt_deg=float(spec.get("max_tilt", 60)))
                plan.append((arm, q, target, err, tilt))
        olds = {arm.hand: arm.step for arm, *_ in plan}
        if speed:
            for arm, *_ in plan:
                arm.step = float(speed) * real_arm.TICK_S
        try:
            real_arm.move_together([(arm, q) for arm, q, *_ in plan])
        finally:
            for arm, *_ in plan:
                arm.step = olds[arm.hand]
        return success(**{arm.hand: self._facts(arm.facts(*arm.settle(), err, tilt, target)) for arm, q, target, err, tilt in plan})

    def jaw(self, hand, value=None, gap_mm=None):
        self._ready(hand)
        call = dict(hand=hand, value=value) if value is not None else dict(hand=hand, gap_mm=gap_mm)
        return self.bench.gripper(call)

    def open_jaw(self, hand, value=80.0):
        self._ready(hand)
        return self.bench.open(dict(hand=hand, value=value))

    def close_jaw(self, hand, soft=False):
        self._ready(hand)
        return self.bench.close(dict(hand=hand, soft=soft))

    def sense(self, hand):
        self._ready(hand)
        return self.bench.sense(dict(hand=hand))

    def picture(self, name="picture"):
        """All three cameras now, plus a copy of the tower picture with a pixel grid and both fingertips marked."""
        photos = self.bench.snap(str(name))
        if "tower" in photos:
            import cv2
            marks = []
            for hand, colour in (("left", (255, 0, 255)), ("right", (0, 0, 255))):
                px = self._arm_state(hand)["tip_tower_px"]
                if px is not None:
                    marks.append((px, f"{hand} tip", colour))
            grid = photos["tower"].replace(".jpg", "-grid.jpg")
            cv2.imwrite(grid, tower.annotate(cv2.imread(photos["tower"]), marks))
            photos["tower_grid"] = grid
        return success(photos=photos)

    def pixel_to_table(self, u, v, height=0.0):
        """The board point where the tower ray through pixel (u, v) is height mm above the table."""
        p = tower.table_point([float(u), float(v)], float(height))
        return success(x=round(float(p[0]), 1), y=round(float(p[1]), 1), height=float(height))

    def table_to_pixel(self, x, y, height=0.0):
        uv = tower.project([self._point(x, y, height)])[0]
        if uv is None:
            raise ValueError("The tower camera does not see that point.")
        return success(u=round(float(uv[0]), 1), v=round(float(uv[1]), 1))

    def wait(self, seconds=1.0):
        return self.bench.wait(dict(s=float(seconds)))

    def fold(self, hand):
        """Fold the arm and switch its motors off (released and opened again, as a bench command ends); its next
        motion switches it back on."""
        arm = self.arms[hand]
        if not arm.motors_on:
            return success(folded=arm.is_folded(), note="motors already off")
        result = self.bench.fold(dict(hand=hand))
        if arm.is_folded():
            arm.__exit__(None, None, None)
            fresh = self.station.arm(hand, 60.0)
            fresh.__enter__()
            fresh.others = arm.others
            self.arms[hand] = fresh
        return result

    OPS = ("state", "move_joints", "move_tip", "move_both", "jaw", "open_jaw", "close_jaw", "sense", "picture",
           "pixel_to_table", "table_to_pixel", "wait", "fold")

    # -- serving ------------------------------------------------------------------------------------------
    def handle(self, op, args):
        if op not in self.OPS:
            return failure("precondition_failed", f"Unknown operation {op!r}. Operations: {', '.join(self.OPS)}.")
        if op in MOTION and self.max_calls and self.calls >= self.max_calls:
            return dict(failure("precondition_failed", f"The trial's call budget ({self.max_calls} motion calls) is "
                                "used up. Nothing moved."), status="refused")
        goals = {hand: dict(arm.goal or {}) for hand, arm in self.arms.items()}
        try:
            result = getattr(self, op)(**args)
        except real_arm.Unreachable as error:
            result = failure("unreachable", str(error), stage=op)
        except real_arm.Blocked as error:
            result = failure("blocked", str(error), stage=op)
        except (ValueError, KeyError, TypeError) as error:
            result = failure("precondition_failed", f"{type(error).__name__}: {error}", stage=op)
        if op in MOTION:
            self.calls += 1
            if not result["ok"] and not real_bench._moved(self.arms, goals):
                result["status"] = "refused"
        flat = {k: v for k, v in result.items() if k != "measurements"}    # scripts read r["tip"], not nested
        flat.update(result.get("measurements") or {})
        return plain(flat)

    def serve(self):
        (self.inbox / "ready").write_text(str(time.time()))
        while not self.stopping and not (self.inbox / "stop").exists():
            requests = sorted(self.inbox.glob("*.req.json"))
            if not requests:
                time.sleep(POLL_S)
                continue
            for request in requests:
                self._serve(request)

    def _serve(self, request):
        name = request.name.removesuffix(".req.json")
        started = time.time()
        try:
            asked = json.loads(request.read_text())
            op, args = asked.get("op"), asked.get("args") or {}
            result = self.handle(op, args)
        except Exception as error:  # noqa: BLE001 - the model gets the error, the trial goes on
            op, args, result = "?", {}, failure("precondition_failed", f"{type(error).__name__}: {error}")
        request.unlink(missing_ok=True)
        tmp = self.inbox / f"{name}.out.tmp"
        tmp.write_text(json.dumps(result))
        tmp.rename(self.inbox / f"{name}.done.json")
        event = dict(t=round(started, 2), s=round(time.time() - started, 3), command=f"code.{op}", args=args)
        if op in MOTION:
            event["results"] = [dict(skill=op, ok=result.get("ok"), status=result.get("status"),
                                     failed_stage=result.get("failed_stage"), reason=result.get("reason"))]
        with open(self.folder / "events.jsonl", "a") as f:
            f.write(json.dumps(plain(event)) + "\n")
        if op in MOTION and self.station.twin is not None:
            self.station.twin.save()                     # the trial record (and state) on disk as the trial goes

    def close(self):
        for arm in self.arms.values():
            try:
                arm.holding = arm.still_holding()
            except Exception:  # noqa: BLE001
                pass
            arm.__exit__(None, None, None)
        for cam in self.cams.values():
            cam.close()
        self.station.close()
        (self.inbox / "stopped").write_text(str(time.time()))


def main(argv=None):
    folder = Path((argv or sys.argv[1:])[0])
    server = ArmServer(folder)

    def stop(*_):
        server.stopping = True

    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve()
    finally:
        server.close()


if __name__ == "__main__":
    main()
