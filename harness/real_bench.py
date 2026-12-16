"""Real-arm bench: see the table, ask where things are, and run batches of skill calls on both arms
(or on the station twin with --twin).

The decider (the run-time model, a person, or a builder in chat) picks the hands, the points and the order of
calls. This module only carries them out and reports what happened, the same contract as the
simulation skills: calls run in order and stop at the first failure. Arms stay up and holding
between batches until a `fold` call or the `fold` command.

  PY=python                                        # an environment with LeRobot, for the real arms
  $PY -m harness.real_bench look | state | where --px U V --height-mm H | run --calls '[...]' | fold
  .venv/bin/python -m harness.real_bench --twin ... # the same commands on the station twin
  .venv/bin/python -m harness.real_bench --twin truth   # grading only

See docs/OPERATING.md for every skill.

Inside a trial (eval.agent_trial sets BENCH_TRIAL to the trial folder), the trial's tool level
decides which skills and commands exist, every command is logged to the trial's events.jsonl, run
folders go inside the trial folder, and `truth` is refused (it is for the grader).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import cv2
import numpy as np

from motion import real_arm, table_plane
from perception import changes as changing, locate as locating, tower, wrist

ROOT = Path(__file__).resolve().parents[1]
HANDS = ("left", "right")


def camera_devices():
    """Each camera's device index, from the station file (station.toml). `cameras` shows what each index sees."""
    from world import station as stations
    return {name: cam.device for name, cam in stations.current().cameras.items()}


def _device(args, name):
    """The device index for a camera: the command line's, else the station file's (None: not on this station)."""
    index = getattr(args, name, None)
    return camera_devices().get(name) if index is None else index


def trial():
    """The open trial ({folder, tools, ...}) when BENCH_TRIAL names one, else None."""
    folder = os.environ.get("BENCH_TRIAL")
    if not folder:
        return None
    info = json.loads((Path(folder) / "trial.json").read_text())
    return {**info, "folder": Path(folder)}


SESSIONS = ROOT / "runs" / "sessions"


def session():
    """The recording session open now ({folder, kind, ...}), or None. `./so101 record start` opens one
    (eval/session.py) and names it in runs/sessions/current. A trial keeps its own record, so inside a trial
    there is no session."""
    if os.environ.get("BENCH_TRIAL"):
        return None
    pointer = SESSIONS / "current"
    try:
        folder = Path(pointer.read_text().strip())
        info = json.loads((folder / "session.json").read_text())
    except (OSError, ValueError):
        return None
    return None if info.get("stopped") else {**info, "folder": folder}


def use_session(open_session, twin):
    """Point this command at the session's recorder: its live camera frames (so no camera is opened here,
    and pictures come at once) and its joint log. Only for the real arms, and only while the recorder runs."""
    if not open_session or twin:
        return False
    live = open_session["folder"] / "live"
    if not (live / "RUNNING").exists():
        return False
    os.environ.setdefault("BENCH_LIVE_DIR", str(live))
    os.environ.setdefault("BENCH_TELEMETRY", str(open_session["folder"] / "telemetry.jsonl"))
    return True


# The SkillResult shape of harness/contracts.py, without importing it: that module pulls in
# MuJoCo, which the LeRobot environment does not have.
def plain(value):
    return json.loads(json.dumps(value, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def success(**measurements):
    return dict(ok=True, status="ok", reason=None, measurements=plain(measurements))


def failure(code, sentence, stage=None, **measurements):
    """status is "failed" here; the run loop makes it "refused" when nothing moved. failed_stage names
    the part of the skill that failed (descend, close, lift, carry ...), so results can be grouped."""
    out = dict(ok=False, status="failed", reason=f"{code}: {sentence}", measurements=plain(measurements))
    if stage:
        out["failed_stage"] = stage
    return out


class Station:
    """Where arms and cameras come from: the real station, or the twin."""

    def __init__(self, args):
        self.twin = None
        self.max_step = getattr(args, "max_step", real_arm.MAX_STEP_DEG)
        if getattr(args, "twin", False):
            from harness import real_twin
            state = args.twin_state or real_twin.STATE_DIR
            self.twin = real_twin.Twin(args.scene, state_dir=state, fresh=args.fresh)
            self.backend = real_twin.TwinBackend(self.twin, self.max_step)
            real_arm.CLOCK = real_twin.SimClock(self.twin)
            real_arm.BODY_MARGIN_MM = real_arm.BODY_MARGIN_TWIN_MM   # the body model, twin first
            self._camera = lambda name, index: real_twin.TwinCamera(self.twin, name)
        else:
            self.backend = real_arm.LeRobotBackend(self.max_step)
            self._camera = lambda name, index: tower.camera(name, index)   # the recorder's frames in a recorded trial
        self.kind = "twin" if self.twin else "real"

    def arm(self, hand, speed=60.0):
        return real_arm.RealArm(hand, speed_deg_s=speed, backend=self.backend)

    def cameras(self, args):
        cams = {}
        for name in ("tower", "left_wrist", "right_wrist"):
            index = _device(args, name)
            if index is None or index < 0:
                continue
            try:
                cams[name] = self._camera(name, index)
            except Exception as error:  # noqa: BLE001 - a missing camera is reported, not fatal
                print(f"{name} camera {index} not opened: {error}")
        return cams

    def folder(self, kind):
        stamp = time.strftime('%Y%m%d-%H%M%S')
        open_trial = trial()
        base = open_trial["folder"] / "runs" if open_trial else ROOT / "runs" / "real"
        for n in range(100):
            folder = base / f"{stamp}{'' if n == 0 else f'.{n}'}-{self.kind}-{kind}"
            try:
                folder.mkdir(parents=True)
                self.last_folder = folder
                return folder
            except FileExistsError:
                continue
        raise RuntimeError("Too many runs in one second.")

    def close(self):
        if self.twin is not None:
            self.twin.save()
            self.twin.close()


# -- read-only commands ---------------------------------------------------------------------

CAMERA_ACCESS = ("No camera opened. On macOS, the app that runs this command needs camera access: System Settings > "
                 "Privacy & Security > Camera. An agent app's own shell may never be asked, so run ./so101 cameras "
                 "yourself in a terminal (Terminal or iTerm asks the first time).")
CAMERA_HINT = ("Which is which: the overhead picture shows the table and both arms. To tell the wrist cameras apart, "
               "cover one wrist camera's lens and run this again: its picture goes dark. A laptop's own camera or a "
               "phone nearby (macOS Continuity Camera) can take an index too.")


def cameras(station, args):
    folder = station.folder("cameras")
    opened = 0
    for index in range(4):
        try:
            cam = tower.Tower(index)
        except Exception as error:  # noqa: BLE001
            print(f"camera {index}: {error}")
            continue
        cv2.imwrite(str(folder / f"camera{index}.jpg"), cam.read())
        cam.close()
        opened += 1
        print(f"camera {index}: {folder / f'camera{index}.jpg'}")
    print(CAMERA_HINT if opened else CAMERA_ACCESS)


def _arm_state(station, hand):
    arm = station.arm(hand)
    with arm:
        q = arm.read()
        tip = arm.tip_board_mm(q)
        return dict(motors_on=arm.torque_on(), folded=arm.is_folded(), joints={k: round(v, 1) for k, v in q.items()},
                    tip_board_mm=np.round(tip, 1).tolist(), tip_below_tool_mm=arm.tip_below_tool_mm,
                    base_board_mm=np.round(arm.frames.board_from_base[:3, 3], 1).tolist(),
                    tip_tower_px=tower.project([tip])[0])


def state(station, args):
    out = {}
    for hand in HANDS:
        try:
            out[hand] = _arm_state(station, hand)
        except Exception as error:  # noqa: BLE001
            out[hand] = f"not read: {error}"
    print(json.dumps(plain(out), indent=1))
    return out


def look(station, args):
    folder = station.folder("look")
    cams = station.cameras(args)
    arms = {}
    for hand in HANDS:
        try:
            arms[hand] = _arm_state(station, hand)
        except Exception as error:  # noqa: BLE001
            arms[hand] = f"not read: {error}"
    marks = []
    for hand, colour in (("left", (255, 0, 255)), ("right", (0, 0, 255))):
        if isinstance(arms[hand], dict):
            base_px = tower.project([arms[hand]["base_board_mm"]])[0]
            marks += [(arms[hand]["tip_tower_px"], f"{hand} tip", colour), (base_px, f"{hand} base", colour)]
    files = {}
    for name, cam in cams.items():
        image = cam.read()
        cam.close()
        cv2.imwrite(str(folder / f"{name}.jpg"), image)
        files[name] = str(folder / f"{name}.jpg")
        if name == "tower":
            cv2.imwrite(str(folder / "tower-grid.jpg"), tower.annotate(image, marks))
            files["tower_grid"] = str(folder / "tower-grid.jpg")
    (folder / "state.json").write_text(json.dumps(plain(arms), indent=1))
    print(json.dumps(plain(dict(files=files, arms=arms)), indent=1))


def where(station, args):
    h = args.height_mm
    top = tower.table_point(args.px, h)
    ground = tower.above_table(top, -h)
    out = dict(visible_point_board_mm=np.round(top, 1).tolist(), table_below_board_mm=np.round(ground, 1).tolist())
    for hand in HANDS:
        frames = real_arm.Frames(hand)
        out[hand] = dict(distance_from_base_mm=round(float(np.linalg.norm(frames.to_base_m(ground)[:2]) * 1000)))
        for name, height in (("hover_60", h + 60.0), ("grip", max(h / 2, 12.0))):
            try:
                q, err, tilt = real_arm.solve_reach(frames.to_base_m(tower.above_table(ground, height)), frames.down)
                out[hand][name] = dict(tilt_deg=round(tilt, 1), joints=[round(v, 1) for v in q])
            except real_arm.Unreachable as error:
                out[hand][name] = f"unreachable: {error}"
    print(json.dumps(out, indent=1))


def _reach(ground, h):
    out = {}
    for hand in HANDS:
        frames = real_arm.Frames(hand)
        entry = dict(distance_from_base_mm=round(float(np.linalg.norm(frames.to_base_m(ground)[:2]) * 1000)))
        try:
            _, _, tilt = real_arm.solve_reach(frames.to_base_m(tower.above_table(ground, max(h / 2, 12.0))), frames.down)
            entry["grip_tilt_deg"] = round(tilt, 1)
        except real_arm.Unreachable as error:
            entry["grip"] = f"unreachable: {error}"
        out[hand] = entry
    return out


def locate(station, args):
    """Where a thing is, from a fresh tower picture: --box x0 y0 x1 y1 around it (best) and/or --px U V on
    it, with --height-mm when its height is known. Nothing moves."""
    cam = station._camera("tower", _device(args, "tower"))
    try:
        image = cam.read()
    finally:
        cam.close()
    folder = station.folder("locate")
    cv2.imwrite(str(folder / "tower.jpg"), image)
    found = locating.at_pixel(image, args.px, height_mm=args.height_mm, box=args.box)
    drawn = [np.array(found.pop("outline_px"), np.int32)]
    ground = np.asarray(found["centre_board_mm"], float)
    found["reach"] = _reach(ground, float(found["top_height_mm"]))
    overlay = image.copy()
    cv2.polylines(overlay, [d.reshape(-1, 1, 2) for d in drawn], True, (0, 255, 255), 2)
    centre_px = tower.project([tower.above_table(ground, float(found["top_height_mm"]))])[0]
    if centre_px is not None:
        cv2.drawMarker(overlay, tuple(int(v) for v in centre_px), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.imwrite(str(folder / "located.jpg"), overlay)
    found["picture"] = str(folder / "located.jpg")
    print(json.dumps(plain(found), indent=1))
    return found


RECENT_S = 12 * 3600     # outside a trial, a reference older than this belongs to another session


def _save_mark(station, name, image, arms):
    """Save a tower picture (and the arms' state) as a reference for `changes --since NAME`."""
    folder = station.folder(f"mark-{_mark_name(name)}")
    cv2.imwrite(str(folder / "tower.jpg"), image)
    (folder / "state.json").write_text(json.dumps(plain(arms), indent=1))
    return folder


def _reference(station, since):
    """The tower picture (and arm joints) to compare with: the named mark, else the trial's start picture,
    else (outside a trial) the newest recent mark, else the first recent look. Twin and real references are
    kept apart. Returns (image, arms, label, folder)."""
    open_trial = trial()
    base = open_trial["folder"] / "runs" if open_trial else ROOT / "runs" / "real"
    kind = station.kind
    recent = (lambda f: True) if open_trial else (lambda f: f.stat().st_mtime > time.time() - RECENT_S)
    marks = [f for f in sorted(base.glob(f"*-{kind}-mark-*")) if recent(f)]
    looks = [f for f in sorted(base.glob(f"*-{kind}-look")) if recent(f)]
    when = lambda f: time.strftime("%H:%M:%S", time.localtime(f.stat().st_mtime))
    if since:
        found = [f for f in marks if f.name.endswith(f"-mark-{_mark_name(since)}")]
        if not found:
            raise ValueError(f"No mark named {since!r}: make one first with `changes --mark {since}`.")
        folder, label = found[-1], f"mark {since}"
    elif open_trial and looks:
        folder, label = looks[0], "trial start"
    elif marks:
        folder = marks[-1]
        label = f"mark {folder.name.split('-mark-', 1)[1]} (saved {when(folder)})"
    elif looks:
        folder, label = looks[0], f"the first look in the last 12 hours ({when(looks[0])}); `changes --mark start` sets your own"
    else:
        raise ValueError("Nothing to compare with: mark the table first with `changes --mark start`.")
    image = cv2.imread(str(folder / "tower.jpg"))
    if image is None:
        raise ValueError(f"The reference picture in {folder} is missing.")
    state_file = folder / "state.json"
    arms = json.loads(state_file.read_text()) if state_file.exists() else {}
    return image, arms, label, folder


def _mark_fresh_twin(station, args):
    """A reset twin is a new table: save it as the mark "start", so `changes` compares with it by default."""
    cam = station._camera("tower", _device(args, "tower"))
    try:
        image = cam.read()
    finally:
        cam.close()
    _save_mark(station, "start", image, {hand: _arm_state(station, hand) for hand in HANDS})


def _mark_name(name):
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(name)).strip("_") or "mark"


def _arm_lines(*arm_states):
    lines = []
    for arms in arm_states:
        for hand, s in (arms or {}).items():
            if isinstance(s, dict) and s.get("joints"):
                lines.append(real_arm.arm_points_board(hand, [s["joints"][j] for j in real_arm.ARM]))
    return lines


def changes(station, args):
    """What changed on the table since a reference tower picture: the trial's start (default in a trial),
    or a picture saved with --mark NAME (then --since NAME). Both arms are left out, in both pictures. Lists
    each changed region: its pixel box, centre on the table (board mm), size (mm), and how far it moved
    (moved_mm) when that can be told. The picture shows the reference and now side by side. Nothing moves."""
    cam = station._camera("tower", _device(args, "tower"))
    try:
        image = cam.read()
    finally:
        cam.close()
    arms = {}
    for hand in HANDS:
        try:
            arms[hand] = _arm_state(station, hand)
        except Exception as error:  # noqa: BLE001
            arms[hand] = f"not read: {error}"
    if args.mark:
        folder = _save_mark(station, args.mark, image, arms)
        out = dict(marked=_mark_name(args.mark), picture=str(folder / "tower.jpg"),
                   next=f"Later, `changes --since {_mark_name(args.mark)}` lists what moved since now.")
        print(json.dumps(out, indent=1))
        return out
    before, before_arms, label, ref = _reference(station, args.since)
    valid = changing.table_mask(image.shape)
    ignore = changing.arm_mask(image.shape, _arm_lines(arms, before_arms))
    regions = changing.compare(before, image, ignore, valid=valid, min_mm=args.min_mm)
    folder = station.folder("changes")
    cv2.imwrite(str(folder / "tower.jpg"), image)
    cv2.imwrite(str(folder / "changes.jpg"), changing.picture(before, image, regions, ignore=ignore, valid=valid))
    out = dict(since=label, reference_picture=str(ref / "tower.jpg"), picture=str(folder / "changes.jpg"),
               changed=len(regions), regions=regions,
               note="Regions include what you moved on purpose. A region with no moved_mm changed in look "
                    "(gone, new, filled, turned). The arms and anything outside the table area were not compared "
                    "(dimmed in the picture).")
    print(json.dumps(plain(out), indent=1))
    return out


def truth(station, args):
    if station.twin is None:
        raise SystemExit("truth exists only in the twin.")
    print(json.dumps(station.twin.truth(), indent=1))


# -- skills ----------------------------------------------------------------------------------

HAND_GAP_MM = 20.0     # holds between the hands: the two hands never come closer than this to each other
HANDS_TOUCH_MM = 2.0   # the two arms' measured gap (body model) at or below this: they touch each other
HOLD_PLAN_SPARE_MM = 3.0   # holds plan their room this much inside the body model's margin
CALIBRATE_HIGH_MM = 25.0   # calibrate_tip: a first touch this far above the expected table is not the table
HELD_AT_END_MM = 3.0       # a descent that ran out with its lag grown this much was probably touching at the end
FEEL_FROM_MM = 20.0        # contact skills move fast to this far above where the surface should be, then feel


def fast_part(above_mm):
    """How much of a descent that starts above_mm over the expected surface can go fast: down to FEEL_FROM_MM."""
    return max(0.0, float(above_mm) - FEEL_FROM_MM)


def _keep_traces(result, folder, name):
    """Move each descent's step-by-step trace out of a result into a file in the run folder, leaving its path
    (trace_file), so the result the model reads stays short."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get("trace"), list):
                path = Path(folder) / f"{name}-descent{len(found) + 1}.json"
                path.write_text(json.dumps(plain(node.pop("trace")), indent=1))
                node["trace_file"] = str(path)
                found.append(path)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(result)
    return result


def held_at_end(probe):
    """The sentence to add to a no_contact result when the hand was being held back as the range ran out."""
    held = float(probe.get("held_back_mm") or 0.0)
    if held < HELD_AT_END_MM:
        return ""
    return (f" On the last steps the hand was held back {held:.0f} mm, so it was probably touching something right "
            "at the end of the range; it stopped just above, not pressing. A larger max_mm, or a corrected "
            "fingertip estimate, finds it.")


class _Follow:
    """For align and teach_align: slides the hand at its height (out from its base, across) without turning the
    wrist camera, and finds the thing again in the wrist picture. Moves are in the arm's own out/across frame,
    so a picture shift per mm measured at teaching holds wherever the base has turned."""

    def __init__(self, bench, arm, cam, area, held):
        self.bench, self.arm, self.cam, self.area, self.held = bench, arm, cam, area, held
        self.moves = []

    def delta(self, d):
        arm = self.arm
        down = arm.frames.down_in_board
        out = arm.tip_board_mm(arm.goal) - arm.frames.to_board_mm(real_arm.kin._ORIGINS[0][0])
        out -= (out @ down) * down
        out /= max(np.linalg.norm(out), 1e-9)
        return float(d[0]) * out + float(d[1]) * np.cross(down, out)

    def shift(self, d):
        here = self.arm.tip_board_mm(self.arm.goal)
        delta = self.delta(d)
        facts = self.arm.straight(here, here + delta, **self.held)
        self.moves.append(np.round(delta[:2], 1).tolist())
        if not facts["arrived"]:
            raise real_arm.Blocked(f"Stopped short while aligning: joints off by {facts['off_deg']}.")

    def find(self, near, goal=None):
        """(centre, how much its outline grew) near a pixel, or (None, None). It may grow a lot as it comes out
        from behind a jaw; it may not shrink to a speck. Each sighting is saved, outlined, in the run folder."""
        image = self.cam.read()
        centre, area, mask = self.bench._find_in_wrist(image, near, self.area, spread=25.0)
        if mask is not None:
            self.bench._seen(self.arm, image, mask, centre, near if goal is None else goal, "align-seen")
        if centre is None or area < 0.3 * self.area:
            return None, None
        grew, self.area = area / self.area, area
        return centre, grew

    def measure(self, centre, step):
        """Two test moves, out then across: px of picture shift per mm (2x2), or None if the thing was lost."""
        J = np.zeros((2, 2))
        for k in range(2):
            for sign in (1.0, -1.0):                          # a test move that hides it: back, and the other way
                d = np.zeros(2)
                d[k] = sign * step
                self.shift(d)
                moved, _ = self.find(centre)
                if moved is not None:
                    J[:, k] = (moved - centre) / d[k]
                    centre = moved
                    break
                self.shift(-d)
            else:
                return None, centre
        return J, centre


def _moves_like_a_thing(J):
    """A thing on the table shifts in the wrist picture, and differently for the two test moves; the hand's
    own shadow and the jaws do not."""
    lengths = np.linalg.norm(J, axis=0)
    return lengths.min() >= 0.5 and abs(np.linalg.det(J)) >= 0.1 * lengths.prod()


class Bench:
    """Runs one batch. Every skill takes `hand`; points are tower pixels (`px` + `height_mm`) or
    board millimetres (`xyz_mm`)."""

    SKILLS = ("move_to", "hover", "path", "move_by", "lift", "lower", "retreat", "descend", "align", "teach_align",
              "grasp", "pinch", "carry", "place", "push", "nudge", "turn_wrist", "gripper", "open", "close", "joints", "together", "handover",
              "two_hand_grasp", "hold_between", "two_hand_place", "sense", "empty_close", "calibrate_tip", "table_survey", "set_tip",
              "recover", "photo", "wait", "fold")

    def __init__(self, arms, cams, folder, default_hand):
        self.arms, self.cams, self.folder, self.default = arms, cams, folder, default_hand
        self.shot = 0

    def arm(self, call, key="hand"):
        hand = call.get(key, self.default)
        if hand not in self.arms:
            raise ValueError(f"Hand {hand!r} is not powered in this batch.")
        return self.arms[hand]

    def snap(self, name):
        self.shot += 1
        saved = {}
        for cam_name, cam in self.cams.items():
            path = self.folder / f"{self.shot:02d}-{name}-{cam_name}.jpg"
            cv2.imwrite(str(path), cam.read())
            saved[cam_name] = str(path)
        return saved

    def photo(self, call):
        """Pictures from every camera now."""
        return success(photos=self.snap(call.get("name", "photo")))

    def wrist_view(self, arm):
        """This hand's wrist picture now, or None without that camera."""
        cam = self.cams.get(f"{arm.hand}_wrist")
        return None if cam is None else cam.read()

    def wrist_check(self, arm, before, after):
        """One small picture of the space between the jaw tips: from above the thing before the descent
        (left half) and after the lift (right half). See perception.wrist."""
        if before is None or after is None:
            return None
        box = wrist.box_for(arm.backend.name, f"{arm.hand}_wrist")
        self.shot += 1
        path = self.folder / f"{self.shot:02d}-{arm.hand}-wrist-check.jpg"
        cv2.imwrite(str(path), wrist.side_by_side(before, after, box))
        return str(path)

    # points ------------------------------------------------------------------------------
    @staticmethod
    def ground(call):
        """(height of the named thing, the table point under it) from px+height_mm or xyz_mm."""
        h = float(call.get("height_mm", 0.0))
        if "xyz_mm" in call:
            return h, tower.above_table(tower.on_table(call["xyz_mm"]), 0.0)
        return h, tower.above_table(tower.table_point(call["px"], h), -h)

    @staticmethod
    def table_delta(call):
        """Table-frame mm (x right in the tower picture, y away from the arms, z up) to a board delta."""
        return np.array([float(call.get("dx_mm", 0)), -float(call.get("dy_mm", 0)), -float(call.get("dz_mm", 0))])

    @staticmethod
    def _opts(call):
        return dict(roll_deg=call.get("roll_deg"), max_tilt_deg=float(call.get("max_tilt_deg", real_arm.DEFAULT_TILT_DEG)))

    def _aim(self, arm, call, point):
        """Turn across_deg (which way the jaws should close, table frame) into roll_deg for this point."""
        opts = self._opts(call)
        if call.get("across_deg") is not None and call.get("roll_deg") is None:
            opts["roll_deg"] = arm.roll_for(point, float(call["across_deg"]), max_tilt_deg=opts["max_tilt_deg"])
        return opts

    def _transit(self, arm, target, opts, clearance_mm=40.0):
        """Reach target without sweeping through things on the table: cross at a travel height above the
        target (lowered for far targets the arm cannot reach high above), then come straight down."""
        here = arm.tip_board_mm(arm.goal)
        target_h = tower.height_above_table(target)
        over = None
        for travel in (target_h + clearance_mm, target_h + 0.6 * clearance_mm, target_h + 15.0):
            candidate = tower.above_table(tower.on_table(target), travel)
            try:
                arm.solve(candidate, **opts)
                over = candidate
                break
            except real_arm.Unreachable:
                continue
        if over is None:
            return dict(arm.reach(target, **opts), travel_height_mm=None)
        legs = []
        if tower.height_above_table(here) > travel + 5:
            legs.append(arm.reach(over, **opts))                    # coming down from above: nothing in the way
        else:
            up = tower.above_table(tower.on_table(here), travel)
            for a, b in ((here, up), (up, over)):
                if np.linalg.norm(b - a) >= 2 and (not legs or legs[-1]["arrived"]):
                    legs.append(arm.straight(a, b, **opts))
        if (not legs or legs[-1]["arrived"]) and np.linalg.norm(target - over) >= 2:
            legs.append(arm.straight(over, target, **opts))
        if not legs:
            legs.append(arm.reach(target, **opts))
        return dict(legs[-1], travel_height_mm=round(travel, 1))

    def _result(self, arm, facts, name):
        facts["photos"] = self.snap(f"{arm.hand}-{name}")
        if not facts.get("arrived", True):
            return failure("blocked", f"The {arm.hand} arm stopped short: joints off by {facts.get('off_deg')}. "
                           "Try recover, a nearer point, or a slower speed.", stage=name, **facts)
        return success(**facts)

    def _target(self, call, default_above=0.0):
        if "xyz_mm" in call and "height_mm" not in call:
            return np.asarray(call["xyz_mm"], float) - float(call.get("above_mm", default_above)) * tower.down()
        h, ground = self.ground(call)
        return tower.above_table(ground, h + float(call.get("above_mm", default_above)))

    # motion skills -----------------------------------------------------------------------
    def move_to(self, call):
        """Fingertip to a point (px + height_mm, or xyz_mm), fingers as near pointing down as possible."""
        arm = self.arm(call)
        target = self._target(call)
        opts = self._aim(arm, call, target)
        if call.get("transit"):
            return self._result(arm, self._transit(arm, target, opts, float(call.get("clearance_mm", 40))), "move_to")
        if call.get("straight"):
            return self._result(arm, arm.straight(arm.tip_board_mm(arm.goal), target, **opts), "move_to")
        return self._result(arm, arm.reach(target, **opts), "move_to")

    def hover(self, call):
        """move_to, above_mm (default 60) over the point."""
        return self.move_to({**call, "above_mm": call.get("above_mm", 60)})

    def path(self, call):
        """Visit waypoints in order ({"points": [{px,height_mm,above_mm} or {xyz_mm}], "straight": bool})."""
        arm = self.arm(call)
        legs = []
        for point in call["points"]:
            target = self._target(point)
            opts = self._opts({**call, **point})
            facts = (arm.straight(arm.tip_board_mm(arm.goal), target, **opts) if call.get("straight")
                     else arm.reach(target, **opts))
            legs.append(facts)
            if not facts["arrived"]:
                break
        return self._result(arm, dict(arrived=legs[-1]["arrived"], off_deg=legs[-1]["off_deg"], legs=legs), "path")

    def move_by(self, call):
        """Straight relative move by dx_mm, dy_mm, dz_mm (table frame: x right, y away from the arms, z up)."""
        arm = self.arm(call)
        here = arm.tip_board_mm(arm.goal)
        return self._result(arm, arm.straight(here, here + self.table_delta(call), **self._opts(call)), "move_by")

    def lift(self, call):
        """Straight up by mm (default 50)."""
        return self.move_by({**call, "dx_mm": 0, "dy_mm": 0, "dz_mm": float(call.get("mm", 50))})

    def lower(self, call):
        """Straight down by mm (default 30)."""
        return self.move_by({**call, "dx_mm": 0, "dy_mm": 0, "dz_mm": -float(call.get("mm", 30))})

    def retreat(self, call):
        """Up by up_mm, then back toward this arm's own base by back_mm."""
        arm = self.arm(call)
        here = arm.tip_board_mm(arm.goal)
        up = here - float(call.get("up_mm", 40)) * tower.down()
        base = arm.frames.board_from_base[:3, 3]
        toward = base - up
        toward -= (toward @ tower.down()) * tower.down()
        toward /= max(np.linalg.norm(toward), 1e-9)
        first = arm.straight(here, up, **self._opts(call))
        if not first["arrived"]:
            return self._result(arm, first, "retreat")
        return self._result(arm, arm.straight(up, up + float(call.get("back_mm", 60)) * toward, **self._opts(call)), "retreat")

    def descend(self, call):
        """Straight down until the fingertips touch something (or max_mm). Reports where."""
        arm = self.arm(call)
        facts = arm.descend_until_contact(max_mm=float(call.get("max_mm", 150)), fast_mm=float(call.get("fast_mm", 0)),
                                          dwell_s=float(call.get("dwell_s", 0.25)), **self._opts(call))
        facts["contact_height_above_table_mm"] = (round(tower.height_above_table(facts["contact_board_mm"]), 1)
                                                  if facts["contact"] else None)
        facts["photos"] = self.snap(f"{arm.hand}-descend")
        return success(**facts) if facts["contact"] else failure("no_contact", "Nothing touched within max_mm." + held_at_end(facts),
                                                                  **facts)

    def grasp(self, call):
        """Open, come down with the fixed jaw beside the thing (half of width_mm along the jaw axis, so the
        thing sits between the jaws), feel for the table (grip_mm "auto") or stop at grip_mm, close, lift.
        Reports grip (measured) and a wrist_check picture. soft: true for soft things, which can squash flat."""
        arm = self.arm(call)
        h, ground = self.ground(call)
        centre_above = tower.above_table(ground, h + float(call.get("above_mm", 60)))
        opts = self._aim(arm, call, centre_above)
        width = float(call.get("width_mm", min(h, 40.0) if h else 30.0))
        side = width / 2 + float(call.get("side_clear_mm", 4))
        q_above, _, _ = arm.solve(centre_above, **opts)
        shift = -arm.jaw_axis_board({**arm.goal, **q_above}) * side
        above = centre_above + shift
        # Wide enough for the width, and for the moving jaw's curve to pass over the thing's top as the
        # fixed jaw comes down beside it (narrow openings bring that curve down to the fixed tip's level).
        opening = float(call.get("open") or np.clip(max(real_arm.gripper_for_gap(width + 20), 25 + 1.2 * h), 10, 80))
        arm.open(opening)
        first = self._transit(arm, above, opts)
        if not first["arrived"]:
            return self._result(arm, first, "grasp-above")
        view_above = self.wrist_view(arm)
        if call.get("grip_mm", "auto") == "auto":
            near = tower.above_table(ground + shift, float(call.get("feel_from_mm", 20)))
            approach = arm.straight(above, near, **opts)            # precise, fast, to just above the table
            if not approach["arrived"]:
                return self._result(arm, approach, "grasp-descend")
            probe = arm.descend_until_contact(max_mm=float(call.get("feel_from_mm", 20)) + 25, **opts)
            if not probe["contact"]:
                return failure("no_contact", "The fingers went down past the table height without touching anything: "
                               "the point or height is off." + held_at_end(probe), stage="descend", above=first, probe=probe,
                               photos=self.snap(f"{arm.hand}-grasp"))
            landed = tower.height_above_table(probe["contact_board_mm"])
            if landed > max(0.6 * h, 15.0):
                return failure("landed_on_top", f"The descent stopped {landed:.0f} mm above the table: the jaw came down "
                               "on the thing or on something next to it. The fixed jaw is about 25 mm thick on its outer "
                               f"side and the open moving jaw reaches {real_arm.gap_for_gripper(opening):.0f} mm on the "
                               "across_deg side, so both sides of the thing need that much free table. Correct the point, "
                               "give width_mm, turn the jaw (across_deg), open less, or push neighbours away first.",
                               stage="descend", above=first, probe=probe, jaw_across_deg=arm.jaw_across_deg(),
                               photos=self.snap(f"{arm.hand}-grasp"))
            here = arm.tip_board_mm(arm.goal)
            down = arm.reach(here - float(call.get("clear_mm", 3)) * tower.down(), **opts)
            down["probe"] = probe
        else:
            down = arm.straight(above, tower.above_table(ground + shift, float(call["grip_mm"])), **opts)
        return self._close_and_lift(arm, call, name="grasp", lift_ground=ground + shift, h=h, opts=opts, offset_mm=side,
                                    view_above=view_above, facts=dict(above=first, at_grip=down,
                                                                      opened_to=round(opening, 1),
                                                                      jaw_offset_mm=round(side, 1)))

    def pinch(self, call):
        """Take a soft or bunched thing from above (cloth, plush, a pouch), where grasp's fixed jaw finds no
        free table beside it: open (to width_mm + 20 mm if given, else 30), come over the point with the
        open jaws centred on it, go down until the fingertips touch, press press_mm (default 3) into it,
        close, lift. The jaws meet only at their tips, so keep press_mm small for thin or soft things: a
        plush ear pressed 8 mm in sat where the closed jaws leave an 11 mm gap and was not held. soft
        defaults to true. Reports grip and a wrist_check picture, with grasp's failure codes."""
        arm = self.arm(call)
        h, ground = self.ground(call)
        # Not wider than needed: in the twin a 45 opening's closing arc pushed a 30 mm cube aside; 30 held it.
        opening = float(call.get("open") or (np.clip(real_arm.gripper_for_gap(float(call["width_mm"]) + 20), 10, 80)
                                             if call.get("width_mm") else 30.0))
        side = real_arm.gap_for_gripper(opening) / 2                 # the open jaws' middle over the point
        centre_above = tower.above_table(ground, h + float(call.get("above_mm", 40)))
        opts = self._aim(arm, call, centre_above)
        q_above, _, _ = arm.solve(centre_above, **opts)
        shift = -arm.jaw_axis_board({**arm.goal, **q_above}) * side
        above = centre_above + shift
        arm.open(opening)
        first = self._transit(arm, above, opts)
        if not first["arrived"]:
            return self._result(arm, first, "pinch-above")
        view_above = self.wrist_view(arm)
        reach = float(call.get("above_mm", 40)) + float(call.get("below_mm", 40))
        probe = arm.descend_until_contact(max_mm=reach, fast_mm=fast_part(call.get("above_mm", 40)), **opts)
        if not probe["contact"]:
            return failure("no_contact", f"Nothing pushed back within {reach:.0f} mm of the descent: the point or height "
                           "is off, or the thing gave way (a soft thing can tip over instead of pushing back). Look at "
                           "the photos." + held_at_end(probe), stage="descend", above=first, probe=probe,
                           photos=self.snap(f"{arm.hand}-pinch"))
        here = arm.tip_board_mm(arm.goal)
        press = float(call.get("press_mm", 3))
        pressed = arm.straight(here, here + press * tower.down(), **opts) if press > 0 else None
        if pressed is not None and not pressed["arrived"]:
            arm.hold_here()                                          # pressed as far as the thing or table lets it
        return self._close_and_lift(arm, {**call, "soft": call.get("soft", True)}, name="pinch",
                                    lift_ground=ground + shift, h=h, opts=opts, offset_mm=None, view_above=view_above,
                                    facts=dict(above=first, probe=probe, pressed=pressed, opened_to=round(opening, 1)))

    def _close_and_lift(self, arm, call, *, name, lift_ground, h, opts, offset_mm, view_above, facts):
        """The shared end of grasp and pinch: close, lift, measure the hold, picture it, and say honestly
        what happened. offset_mm: the held thing's centre along the jaw axis from the tool point (None:
        half the held width)."""
        holding, reading = arm.close(soft=bool(call.get("soft")))
        # Lift as high as asked if the arm can, else lower: near a base the hand cannot rise far with the
        # fingers pointing down, and a held thing should not be reported as a failed grasp because of that.
        wanted = float(call.get("lift_mm", 80 if name == "grasp" else 60))
        if wanted <= 0:                       # close in place: centres the thing between the jaws, no lift
            held_width = real_arm.gap_for_gripper(reading)
            arm.grip_offset_mm = (held_width / 2 if offset_mm is None else offset_mm) if holding else 0.0
            facts = dict(facts, lifted=None, gripper_closed_at=reading, held_width_mm=round(held_width, 1),
                         photos=self.snap(f"{arm.hand}-{name}"))
            if not holding:
                return failure("missed", f"The jaw closed as far as on nothing. {real_arm.JAW_SHAPE_NOTE}",
                               stage="close", **facts)
            return success(**facts)
        lift = None
        for lift_mm in sorted({wanted, min(wanted, 0.6 * wanted), min(wanted, 30.0)}, reverse=True):
            try:
                lift = arm.straight(arm.tip_board_mm(arm.goal), tower.above_table(lift_ground, h + lift_mm), **opts)
                lift["lift_mm"] = round(lift_mm, 1)
                break
            except real_arm.Unreachable:
                continue
        if lift is None:
            return failure("unreachable", f"Holding ({arm.still_holding()}), but no lift of {wanted:.0f}, "
                           f"{0.6 * wanted:.0f} or 30 mm is reachable from here with the fingers down. Try lift with a "
                           "larger max_tilt_deg, or move_by toward the arm's base first.", stage="lift",
                           holding=arm.still_holding(),
                           gripper_closed_at=reading, held_width_mm=round(real_arm.gap_for_gripper(reading), 1),
                           photos=self.snap(f"{arm.hand}-{name}"))
        grip = arm.grip()
        still = arm.still_holding(grip)
        arm.holding = arm.holding and still
        held_width = real_arm.gap_for_gripper(reading)
        arm.grip_offset_mm = (held_width / 2 if offset_mm is None else offset_mm) if arm.holding else 0.0
        seen = self.wrist_check(arm, view_above, self.wrist_view(arm))
        facts = dict(facts, lifted=lift, gripper_closed_at=reading, held_width_mm=round(held_width, 1), grip=grip,
                     wrist_check=seen, photos=self.snap(f"{arm.hand}-{name}"))
        look = (f" The wrist_check picture ({seen}) shows the space between the jaw tips before the descent (left) "
                "and after the lift (right): the thing in the right half means it came up with the hand.") if seen else ""
        if not holding:
            return failure("missed", f"The jaw closed as far as on nothing (it reads {grip['gripper']}; its empty close "
                           f"is {grip['empty_close_at']}). A soft thing squashed flat reads the same: if it is soft, "
                           f"use soft: true. {real_arm.JAW_SHAPE_NOTE}{look}", stage="close", **facts)
        if not lift["arrived"]:
            return failure("blocked", "Holding, but the lift stopped short. Try recover, or lift less (lift_mm).",
                           stage="lift", **facts)
        if not still:
            return failure("slipped", "The jaw held something but closed fully during the lift.", stage="lift", **facts)
        if arm.held_by == "soft" or grip["verdict"] == "unconfirmed":
            where = (f"The jaw stopped only {grip['above_empty']} above its empty close ({grip['gap_mm']} mm gap), "
                     "and its current is no higher than on nothing" if grip["verdict"] == "unconfirmed" else
                     f"The jaw closed as far as on nothing (it reads {grip['gripper']}; its empty close is "
                     f"{grip['empty_close_at']})")
            soft = (" Held as soft: the jaw cannot tell if it slips later, so look again after a carry."
                    if arm.held_by == "soft" else "")
            return failure("hold_unconfirmed", f"{where}: a soft thing squashed flat, or nothing.{look} If it is "
                           f"held, place works as usual. If not: {real_arm.JAW_SHAPE_NOTE}{soft}", stage="close", **facts)
        return success(**facts)

    def _find_in_wrist(self, image, near, like_area=None, spread=0.0):
        """(centre, area, mask) of the thing at or near pixel `near` in a wrist picture, by SAM. spread > 0 also
        prompts six points that far around it (a thin thing is easy to miss by a few pixels). Of the outlines,
        things only (at most a quarter of the view, not touching the bottom edge, where the jaws are): the one
        nearest `near`, with SAM's confidence, and once one is known, not much smaller than it (it may grow as
        it comes out from behind a jaw). Centre = the outline's centroid, as teach_align records it. GrabCut
        where SAM is missing."""
        h, w = image.shape[:2]
        near = np.clip(np.asarray(near, float), [2, 2], [w - 3, h - 3])
        if locating.sam() is not None:
            points = [near] + [np.clip(near + spread * np.array([np.cos(a), np.sin(a)]), [2, 2], [w - 3, h - 3])
                               for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)] * (spread > 0)
            options = []
            for mask, score, _ in locating.sam_candidates_at(image, [p.tolist() for p in points]):
                area = int(mask.sum())
                if area < 30 or area > 0.25 * h * w or mask[-2:, :].any():
                    continue
                ys, xs = np.nonzero(mask)
                centre = np.array([xs.mean(), ys.mean()])
                size = (max(0.0, np.log(like_area / area)) + 0.2 * max(0.0, np.log(area / like_area))) if like_area else 0.0
                options.append((np.linalg.norm(centre - near) / 40.0 + size - score, centre, area, mask))
            if not options:
                return None, None, None
            _, centre, area, mask = min(options, key=lambda o: o[0])
            return centre, area, mask
        mask, _ = locating.segment(image, near.tolist())
        if mask.sum() < 30:
            return None, None, None
        ys, xs = np.nonzero(mask)
        return np.array([xs.mean(), ys.mean()]), int(len(xs)), mask

    def _seen(self, arm, image, mask, centre, goal, name):
        """A wrist picture with what align is following outlined (green), its centre and the target (blue)."""
        shown = image.copy()
        outline, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shown, outline, -1, (0, 220, 0), 2)
        cv2.circle(shown, tuple(int(round(v)) for v in centre), 5, (0, 220, 0), -1)
        cv2.drawMarker(shown, tuple(int(round(v)) for v in goal), (255, 80, 0), cv2.MARKER_CROSS, 18, 2)
        self.shot += 1
        path = self.folder / f"{self.shot:02d}-{arm.hand}-{name}-seen.jpg"
        cv2.imwrite(str(path), shown)
        return str(path)

    @staticmethod
    def _tilt(arm):
        """How far the fingers lean from straight down now, in degrees."""
        return float(np.degrees(np.arccos(np.clip(arm.finger_board() @ arm.frames.down_in_board, -1, 1))))

    @staticmethod
    def _twin_only(arm, skill):
        """align and teach_align are set aside on the real arms (the owner, 2026-12-13): in the first real test align
        moved centimetres on its own predictions after losing sight of the thing."""
        if arm.backend.name == "real":
            raise ValueError(f"{skill} is set aside on the real arms: it moved on its own guesses in its first real "
                             "test. Use the tower position (locate) with grasp or pinch, which feel for contact. "
                             "Nothing moved.")

    def _align_record(self, arm):
        saved = arm.backend.state_dir / f"align-{arm.hand}.json"
        return json.loads(saved.read_text()) if saved.exists() else {}

    def align(self, call):
        """Centre a thing, or a part of it (an ear, a handle), under the open jaws by watching the wrist camera,
        before descending to pinch or close. Needs this hand's target, taught once with teach_align.
        Usually two calls. First with xyz_mm or px and height_mm (from locate): the open jaws come over it at the
        taught gap (about 70 mm above its top, where it shows beyond the jaw tips) and the wrist picture comes
        back. Then with wrist_px on the thing, or the part to hold, in that picture. No camera calibration: SAM
        finds it again after every move, two test moves (step_mm, 8) measure how the picture shifts per mm,
        then up to max_moves (10) corrections until the move left is under tolerance_mm (3); last, the
        hand steps over it, allowing for how the fingers lean (step_over_mm). Then descend and grasp or pinch."""
        arm = self.arm(call)
        self._twin_only(arm, "align")
        cam = self.cams.get(f"{arm.hand}_wrist")
        if cam is None:
            raise ValueError(f"The {arm.hand} wrist camera is not open in this batch.")
        record = self._align_record(arm)
        if not record.get("target_px"):
            raise ValueError(f"The {arm.hand} hand has no align target yet: teach it once with teach_align.")
        goal = np.asarray(record["target_px"], float)
        # Hold the hand as it was held at teaching (same lean and wrist roll, turned only by the base), so the
        # camera sees the thing as it did then, and on the target means under the jaws.
        held = dict(self._opts(call))
        if record.get("teach_q"):
            held.update(lean=record["teach_q"], roll_deg=record["teach_q"]["wrist_roll"])
        if "xyz_mm" in call or "px" in call:                  # come over the thing at the taught gap first
            arm.open(float(record.get("open", 40.0)))
            over = self._target({**call, "above_mm": float(record.get("gap_mm", 70.0))})
            reached = self._transit(arm, over, held)
            if not reached["arrived"]:
                return self._result(arm, reached, "align-over")
        image = cam.read()
        if not call.get("wrist_px"):
            # No guessing: the hand's own shadow often lies right at the target. Show the view, ask for a point.
            shown = image.copy()
            cv2.drawMarker(shown, tuple(int(round(v)) for v in goal), (255, 80, 0), cv2.MARKER_CROSS, 18, 2)
            self.shot += 1
            path = self.folder / f"{self.shot:02d}-{arm.hand}-align-point-{arm.hand}_wrist.jpg"
            cv2.imwrite(str(path), shown)
            return failure("precondition_failed", "Point at the thing in this wrist picture (wrist_px) and call align "
                           "again; the hand stays here. The blue cross is where it should end up.", stage="point",
                           wrist_picture=str(path), target_px=goal.tolist())
        centre, area, mask = self._find_in_wrist(image, call["wrist_px"])
        if centre is None:
            return failure("missed", "Nothing found at wrist_px in the wrist picture: point at the thing again.",
                           stage="find", photos=self.snap(f"{arm.hand}-align"))
        first = centre
        seen = self._seen(arm, image, mask, centre, goal, "align-start")
        step, tolerance = float(call.get("step_mm", 8.0)), float(call.get("tolerance_mm", 3.0))
        if not record.get("teach_q"):
            held.update(lean=dict(arm.goal))   # at least keep today's lean: a changing lean cancels the motion
        follow = _Follow(self, arm, cam, area, held)
        moves = follow.moves
        if record.get("px_per_mm"):          # measured at teaching, with the thing in clear view
            J = np.array(record["px_per_mm"], float)
        else:
            J, centre = follow.measure(centre, step)
            if J is None:
                return failure("missed", "Lost the thing during the test moves (it may be behind a jaw): move the "
                               "hand a little so it shows clearly, then point at it again (wrist_px).",
                               stage="measure", moves_mm=moves, followed=seen, photos=self.snap(f"{arm.hand}-align"))
            if not _moves_like_a_thing(J):
                return failure("missed", "What align followed did not move with the hand in the wrist picture as a "
                               "thing on the table would: it is probably the hand's own shadow or a jaw (see "
                               "followed). Point at the thing (wrist_px).", stage="measure", moves_mm=moves,
                               followed=seen, px_per_mm=np.round(J, 2).tolist())
        blind, checked = 0, False
        for _ in range(int(call.get("max_moves", 10))):
            d = -np.linalg.solve(J, centre - goal)               # the move left to make, by px per mm
            if blind == 0 and np.linalg.norm(d) <= tolerance:
                break
            cap = float(call.get("max_step_mm", 20.0)) if blind == 0 else 10.0   # small steps while unseen
            d *= min(1.0, cap / max(np.linalg.norm(d), 1e-9))
            follow.shift(d)
            predicted = centre + J @ d
            moved, grew = follow.find(predicted, goal)
            if moved is None:                                 # passing behind a jaw: go on the prediction
                blind += 1
                if blind > 2:
                    return failure("missed", "Lost the thing for three moves while correcting (it may be behind a "
                                   "jaw): point at it again (wrist_px).", stage="align", moves_mm=moves,
                                   followed=seen, photos=self.snap(f"{arm.hand}-align"))
                centre = predicted
                continue
            if not checked and blind == 0:
                checked = True
                if np.linalg.norm(moved - centre) < 0.3 * np.linalg.norm(J @ d):
                    return failure("missed", "What align followed hardly moved when the hand did: it is probably the "
                                   "hand's own shadow or a jaw (see followed). Point at the thing (wrist_px).",
                                   stage="align", moves_mm=moves, followed=seen)
            if blind == 0 and 0.67 < grew < 1.5:              # a jump in outline size moves its centre: no lesson
                J += np.outer((moved - centre) - J @ d, d) / max(float(d @ d), 1e-9)   # Broyden: refine px per mm
            blind = 0
            centre = moved
        offset = float(np.linalg.norm(centre - goal))
        left_mm = float(np.linalg.norm(np.linalg.solve(J, centre - goal))) if blind == 0 else float("inf")
        over_shift = None
        if left_mm <= tolerance and record.get("thing_in_hand_mm"):
            # On the taught ray, the thing sits where it sat at teaching in the hand's own frame. If the fingers
            # now lean differently, that is not straight below: step over it (joint angles only, no camera model).
            down = arm.frames.down_in_board
            v = arm.hand_rotation_board() @ np.asarray(record["thing_in_hand_mm"], float)
            v *= float(record.get("gap_mm", 70.0)) / max(float(v @ down), 1e-6)
            flat = v - (v @ down) * down
            over_shift = np.round(flat, 1).tolist()
            if np.linalg.norm(flat) >= 1.0:
                here = arm.tip_board_mm(arm.goal)
                stepped = arm.straight(here, here + flat, **held)
                if not stepped["arrived"]:
                    return self._result(arm, stepped, "align-over-it")
        q = arm.read()
        middle = arm.tip_board_mm(q) + arm.jaw_axis_board(q) * real_arm.gap_for_gripper(q["gripper"]) / 2
        thing = middle + float(record.get("gap_mm", 70.0)) * arm.frames.down_in_board   # its top, under the jaws
        facts = dict(offset_px_before=round(float(np.linalg.norm(first - goal)), 1), offset_px_after=round(offset, 1),
                     thing_board_mm=np.round(thing, 1).tolist(),
                     step_over_mm=over_shift, tilt_deg=round(self._tilt(arm), 1),
                     target=f"taught {record.get('at')} (gap {record.get('gap_mm')} mm, open {record.get('open')})",
                     moves_mm=moves, followed=seen, tip_board_mm=np.round(arm.tip_board_mm(), 1).tolist(),
                     photos=self.snap(f"{arm.hand}-align"))
        facts["left_mm"] = round(left_mm, 1)
        if left_mm > tolerance:
            return failure("missed", f"Still about {left_mm:.0f} mm from the target after {len(moves)} moves.",
                           stage="align", **facts)
        return success(**facts)

    def teach_align(self, call):
        """Teach align where a thing truly under the middle of the open jaws appears in this hand's wrist picture,
        in two calls. First (no wrist_px): close on a thing where it lies (as grasp: point, height_mm, width_mm,
        across_deg; no lift unless lift_mm), open to open (40), centre the open jaws on it, rise until the tips are gap_mm (70) above
        its top, and return the wrist picture; the arm stays there. Then call teach_align again with wrist_px on
        the thing in that picture: its outline's centre is saved for this station and hand."""
        arm = self.arm(call)
        self._twin_only(arm, "teach_align")
        saved = arm.backend.state_dir / f"align-{arm.hand}.json"
        cam = self.cams.get(f"{arm.hand}_wrist")
        if cam is None:
            raise ValueError(f"The {arm.hand} wrist camera is not open in this batch.")
        if call.get("wrist_px"):
            pending = self._align_record(arm)
            centre, area, _ = self._find_in_wrist(cam.read(), call["wrist_px"])
            if centre is None:
                return failure("missed", "No thing at that pixel in the wrist picture.", stage="teach: mark")
            # How the picture shifts per mm of hand motion, measured now while the thing is in clear view
            # (align reuses it, so a half-hidden first sighting cannot mislead it), then back to the taught pose.
            held = dict(self._opts(call), lean=dict(arm.goal), roll_deg=arm.goal["wrist_roll"])
            follow = _Follow(self, arm, cam, area, held)
            home = arm.tip_board_mm(arm.goal)
            J, _ = follow.measure(centre, float(call.get("step_mm", 8.0)))
            arm.straight(arm.tip_board_mm(arm.goal), home, **held)
            measured = J is not None and _moves_like_a_thing(J)
            record = dict(target_px=[round(float(v), 1) for v in centre], clicked=[round(float(v), 1) for v in call["wrist_px"]],
                          area_px=area, gap_mm=pending.get("gap_mm", 70.0), open=pending.get("open", 40.0),
                          thing_in_hand_mm=pending.get("thing_in_hand_mm"), tilt_deg=pending.get("tilt_deg"),
                          teach_q=pending.get("teach_q"),
                          px_per_mm=np.round(J, 3).tolist() if measured else None,
                          at=time.strftime("%Y-%m-%d %H:%M"), station=arm.backend.name)
            saved.write_text(json.dumps(record))
            return success(**record, photos=self.snap(f"{arm.hand}-teach-align-marked"))
        got = self.grasp({"lift_mm": 0, **{k: v for k, v in call.items() if k not in ("gap_mm", "open")}})
        if not got["ok"]:
            return dict(got, failed_stage=f"teach: {got.get('failed_stage', 'grasp')}")
        m = got["measurements"]
        opts = self._opts(call)
        down = np.asarray(m["at_grip"]["tip_board_mm"], float)
        arm.straight(arm.tip_board_mm(arm.goal), down, **opts)              # set it back where it was
        opening = float(call.get("open", 40.0))
        arm.open(opening)
        here = arm.tip_board_mm(arm.goal)
        axis = arm.jaw_axis_board(arm.goal)
        centred = here + axis * (m["held_width_mm"] / 2 - real_arm.gap_for_gripper(opening) / 2)
        arm.straight(here, centred, **opts)                                  # the open jaws centred on it
        h, gap = float(call.get("height_mm", 0.0)), float(call.get("gap_mm", 70.0))
        arm.straight(centred, tower.above_table(tower.on_table(centred), h + gap), **opts)
        arm.backend.state_dir.mkdir(parents=True, exist_ok=True)
        in_hand = arm.hand_rotation_board().T @ (gap * arm.frames.down_in_board)   # thing's top, from the jaws
        saved.write_text(json.dumps(dict(target_px=None, gap_mm=gap, open=opening, pending=True,
                                         thing_in_hand_mm=np.round(in_hand, 2).tolist(), tilt_deg=round(self._tilt(arm), 1),
                                         teach_q={j: round(float(arm.goal[j]), 2) for j in real_arm.ARM})))
        return success(gap_mm=gap, open=opening, photos=self.snap(f"{arm.hand}-teach-align"),
                       next="Find the thing in this hand's wrist picture and call teach_align again with wrist_px on it.")

    def carry(self, call):
        """Pick a thing up and put it somewhere, checking each stage; failed_stage says where it stopped.
        1. reach: this hand reaches above the thing and above the place, checked before anything moves
           (refused, nothing moved, if not);
        2. take: grasp, or pinch for soft things (take: "pinch", or soft: true);
        3. hold: measured after the lift (a soft hold stops here as hold_unconfirmed: look, then place);
        4. move and set down: place, with the drop check on the way;
        5. placed: with check_box (pixels around where the thing should end up), locate finds it
           within place_tolerance_mm (30) of the place.
        The thing: px or xyz_mm, height_mm, width_mm, across_deg (as grasp). The place: to_px or
        to_xyz_mm, and to_height_mm (the top it is set on). With box (pixels around the thing), a
        missed take re-locates it and tries again, at most repicks (2) times."""
        arm = self.arm(call)
        take = "pinch" if call.get("take") == "pinch" or (call.get("soft") and call.get("take") != "grasp") else "grasp"
        thing = {k: call[k] for k in ("px", "xyz_mm", "height_mm", "width_mm", "across_deg", "open", "soft", "grip_mm",
                                      "press_mm", "lift_mm") if k in call}
        to = dict(px=call["to_px"]) if "to_px" in call else dict(xyz_mm=call["to_xyz_mm"])
        to["height_mm"] = float(call.get("to_height_mm", 0.0))
        opts = self._opts(call)
        for name, spec, above in (("the thing", thing, 60.0), ("the place", to, 50.0)):
            try:
                arm.solve(self._target({**spec, "above_mm": above}), **opts)
            except real_arm.Unreachable as error:
                return failure("unreachable", f"The {arm.hand} hand cannot reach above {name} ({error}). Try the other "
                               "hand, or bring the thing closer first (push).", stage="reach")
        repicks, attempts = int(call.get("repicks", 2)), []
        for attempt in range(repicks + 1):
            got = getattr(self, take)({**thing, "hand": arm.hand})
            attempts.append(dict(where=thing.get("xyz_mm") or thing.get("px"), ok=got["ok"], reason=got["reason"]))
            code = (got["reason"] or "").split(":")[0]
            if got["ok"] or code == "hold_unconfirmed":
                break
            if code not in ("missed", "slipped", "landed_on_top") or "box" not in call or attempt == repicks:
                return dict(got, failed_stage=f"take: {got.get('failed_stage', take)}", attempts=attempts)
            try:                                       # the hand is up after a take: look again
                found = locating.at_pixel(self.cams["tower"].read(), box=call["box"], height_mm=call.get("height_mm"))
            except (KeyError, ValueError) as error:
                return dict(got, failed_stage="take: re-locate", attempts=attempts, relocate_error=str(error))
            thing = {**{k: v for k, v in thing.items() if k != "px"}, "xyz_mm": found["centre_board_mm"]}
        if not got["ok"]:
            return dict(got, failed_stage="hold", attempts=attempts)
        placed = self.place({**to, "hand": arm.hand, **({"roll_deg": call["roll_deg"]} if "roll_deg" in call else {})})
        if not placed["ok"]:
            return dict(placed, failed_stage=f"move: {placed.get('failed_stage', 'place')}", attempts=attempts)
        facts = dict(take=got["measurements"], placed=placed["measurements"], attempts=attempts)
        retried = ({"retried": f"took {len(attempts)} tries; the first ended {attempts[0]['reason'].split(':')[0]}"}
                   if len(attempts) > 1 else {})
        if "check_box" not in call:   # said near the top of the result: a bare ok here was read as "placed"
            return dict(ok=True, status="ok", unverified="The jaw let go over the place, but nothing checked that the "
                        "thing is there. Look at the photos, or move the arm clear and run `changes`; give check_box "
                        "to have carry check it.", **retried,
                        **{k: v for k, v in success(**facts).items() if k not in ("ok", "status")})
        found = locating.at_pixel(self.cams["tower"].read(), box=call["check_box"],
                                  height_mm=call.get("check_height_mm", call.get("height_mm")))
        target = self._target({**to, "above_mm": 0.0})
        off = float(np.linalg.norm(np.asarray(found["centre_board_mm"][:2]) - tower.on_table(target)[:2]))
        facts["placement"] = dict(found_board_mm=found["centre_board_mm"], off_mm=round(off, 1), method=found["method"])
        if off > float(call.get("place_tolerance_mm", 30)):
            return failure("object_not_moved", f"It was set down, but locate finds it {off:.0f} mm from the place.",
                           stage="placed", **facts)
        return dict(ok=True, status="ok", **retried, **{k: v for k, v in success(**facts).items() if k not in ("ok", "status")})

    def place(self, call):
        arm = self.arm(call)
        opts = self._opts(call)
        over = self._target({**call, "above_mm": call.get("above_mm", 50)})
        if arm.holding and arm.grip_offset_mm:   # put the held thing's centre, not the jaw tip, over the target
            over = over - arm.jaw_axis_board({**arm.goal, **arm.solve(over, **opts)[0]}) * arm.grip_offset_mm
        was_holding = arm.holding
        reached = self._transit(arm, over, opts, clearance_mm=float(call.get("carry_clearance_mm", 60)))
        if not reached["arrived"]:
            return self._result(arm, reached, "place")
        reading = arm.read()["gripper"]
        if was_holding and not arm.still_holding():
            arm.holding = False
            return failure("slipped", "The jaw closed fully on the way: the thing fell out during the carry. "
                           "Look for it in the photos.", stage="carry", over=reached, gripper=round(reading, 1),
                           photos=self.snap(f"{arm.hand}-place"))
        lowered = None
        if call.get("lower_mm"):
            lowered = arm.straight(over, over + float(call["lower_mm"]) * tower.down(), **opts)
        arm.open(float(call.get("open", 60)))
        arm.grip_offset_mm = 0.0
        real_arm.CLOCK.sleep(0.4)
        here = arm.tip_board_mm(arm.goal)
        risen = arm.straight(here, here - 50 * tower.down(), **opts)
        return success(over=reached, lowered=lowered, risen=risen, photos=self.snap(f"{arm.hand}-place"))

    def push(self, call):
        """Close the jaw, come down behind the thing, slide it to to_px / to_xyz_mm / by dx_mm,dy_mm, rise."""
        arm = self.arm(call)
        h, ground = self.ground(call)
        opts = self._opts(call)
        if "to_px" in call:
            goal = tower.table_point(call["to_px"], 0.0)
        elif "to_xyz_mm" in call:
            goal = tower.on_table(call["to_xyz_mm"])
        else:
            goal = ground + self.table_delta(call)
        down = tower.down()
        direction = goal - ground
        direction -= (direction @ down) * down
        length = float(np.linalg.norm(direction))
        if length < 5:
            raise ValueError("The push goal is less than 5 mm from the thing.")
        direction /= length
        half = float(call.get("size_mm", 40)) / 2
        contact = float(call.get("contact_mm") or min(max(h / 2, 10.0), 25.0))
        behind = tower.above_table(ground - direction * (half + 25), contact)
        end = tower.above_table(goal - direction * half, contact)
        arm.close()
        arm.holding = False
        over = arm.reach(behind - 60 * down, **opts)
        descend = arm.straight(behind - 60 * down, behind, **opts)
        stroke = arm.straight(behind, end, **opts)
        here = arm.tip_board_mm(arm.goal)
        up = arm.straight(here, here - 50 * down, **opts)
        return self._result(arm, dict(arrived=stroke["arrived"] and up["arrived"], off_deg=stroke["off_deg"], over=over,
                                      descend=descend, stroke=stroke, risen=up, pushed_mm=round(length, 1)), "push")

    def nudge(self, call):
        """A short push: by dx_mm/dy_mm (table frame), default 20 mm away from the arms."""
        if not any(k in call for k in ("to_px", "to_xyz_mm", "dx_mm", "dy_mm")):
            call = {**call, "dy_mm": 20}
        return self.push(call)

    def turn_wrist(self, call):
        """Turn the jaw: across_deg (direction it closes along), roll_deg, or by_deg."""
        arm = self.arm(call)
        roll = call.get("roll_deg")
        if roll is None and call.get("across_deg") is not None:
            roll = arm.roll_for(arm.tip_board_mm(arm.goal), float(call["across_deg"]))
        if roll is None:
            roll = arm.goal["wrist_roll"] + float(call.get("by_deg", 0))
        return self._result(arm, arm.turn_wrist(roll), "turn_wrist")

    def gripper(self, call):
        """Set the jaw: value 0-100 or gap_mm."""
        arm = self.arm(call)
        value = float(call["value"]) if "value" in call else real_arm.gripper_for_gap(float(call["gap_mm"]))
        return success(gripper=arm.set_gripper(value), gap_mm=arm.jaw_gap_mm())

    def open(self, call):
        """Open the jaw (value, default 80)."""
        return success(gripper=self.arm(call).open(float(call.get("value", 80))))

    def close(self, call):
        """Close the jaw; reports holding, held_width_mm and grip (the measured verdict: holding,
        unconfirmed, empty). soft: true counts a close as far as on nothing as a hold of a soft thing."""
        arm = self.arm(call)
        holding, reading = arm.close(soft=bool(call.get("soft")))
        return success(holding=holding, gripper=reading, held_width_mm=round(real_arm.gap_for_gripper(reading), 1),
                       grip=arm.grip())

    def empty_close(self, call):
        """Close the empty jaw and record where it stops: the reading every holding check compares
        against. Runs at each session's first switch-on (arm raised). Best measured again with the
        fingers pointing down as in a grasp: gravity on the jaw shifts it with the pose."""
        return success(**self.arm(call).measure_empty_grip())

    def joints(self, call):
        """Absolute joint targets in degrees ({"targets": {...}}) and/or changes ({"by": {...}})."""
        arm = self.arm(call)
        target = {j: float(v) for j, v in call.get("targets", {}).items()}
        for j, v in call.get("by", {}).items():
            target[j] = arm.goal[j] + float(v)
        unknown = set(target) - set(real_arm.ALL)
        if unknown or not target:
            raise ValueError(f"Give targets or by for joints in {list(real_arm.ALL)}.")
        arrived, off = arm.move(target)
        return self._result(arm, dict(arrived=arrived, off_deg=off,
                                      joints={k: round(v, 1) for k, v in arm.read().items()}), "joints")

    def _solve_sub(self, sub):
        arm = self.arm(sub)
        skill = sub.get("skill")
        if skill in ("move_to", "hover"):
            target = self._target(sub, 60 if skill == "hover" else 0)
            q, err, tilt = arm.solve(target, **self._opts(sub))
        elif skill == "move_by":
            target = arm.tip_board_mm(arm.goal) + self.table_delta(sub)
            q, err, tilt = arm.solve(target, **self._opts(sub))
        elif skill == "joints":
            q = {j: float(v) for j, v in sub.get("targets", {}).items()}
            q.update({j: arm.goal[j] + float(v) for j, v in sub.get("by", {}).items()})
            target, err, tilt = None, 0.0, float("nan")
        else:
            raise ValueError("together takes move_to, hover, move_by or joints sub-calls.")
        return arm, q, target, err, tilt

    def _hands_gap(self):
        """The two arms' smallest gap (mm, surface to surface, body model) at their measured joints, and the parts
        that come closest: a measurement, so it applies whatever keep-out rule is in force."""
        bodies = []
        for hand in HANDS:
            q = self.arms[hand].read()
            bodies.append(real_arm.body_model.arm_body(hand, [q[j] for j in real_arm.ARM], q.get("gripper")))
        return real_arm.body_model.closest(*bodies)

    def _hold_depth(self, at, heights, rolls, deepest):
        """How far (mm past each end of the thing, toward its middle) both hands may be sent, at each of these
        heights (where they squeeze, and where they lift to), with these rolls while every part keeps the body
        model's margin (the jaws may touch). -1 if not even the ends. at(offsets, height) gives each hand's point."""
        jaws = real_arm.body_model.JAWS
        spare = HOLD_PLAN_SPARE_MM                       # the moves re-solve from where the hands are: keep a little more
        allowed = lambda pa, pb: (real_arm.HOLD_JAW_GAP_MM if pa in jaws and pb in jaws else real_arm.BODY_MARGIN_MM) + spare

        def closest(depth):
            worst = None
            for height in heights:
                try:
                    plan = [self._solve_sub({"hand": hand, "skill": "move_to", "xyz_mm": p.tolist(), "max_tilt_deg": 70,
                                             "roll_deg": rolls[hand]})
                            for hand, p in at({hand: depth for hand in HANDS}, height).items()]
                except real_arm.Unreachable:
                    continue                             # a lift this high is tried lower later
                bodies = [real_arm.body_model.arm_body(arm.hand, [q[j] for j in real_arm.ARM], 0.0) for arm, q, *_ in plan]
                c = real_arm._worst([tuple(bodies)], allowed)
                if worst is None or c["gap_mm"] - c["need_mm"] < worst["gap_mm"] - worst["need_mm"]:
                    worst = c
            return worst or dict(gap_mm=np.inf, need_mm=0.0, a="", b="")

        first = closest(0.0)
        if first["gap_mm"] < first["need_mm"]:
            return dict(depth_mm=-1.0, closest=first)
        good, bad = 0.0, max(deepest, 0.0)
        last = closest(bad)
        if last["gap_mm"] >= last["need_mm"]:
            return dict(depth_mm=bad, closest=last)
        while bad - good > 1.0:                          # to the millimetre
            mid = (good + bad) / 2
            c = closest(mid)
            good, bad = (mid, bad) if c["gap_mm"] >= c["need_mm"] else (good, mid)
        return dict(depth_mm=good, closest=first)

    def _clear_rolls(self, poses, call):
        """Each hand's wrist roll for two-hand poses (poses: [(points {hand: board mm}, weight)]): the one the call gives
        ({hand}_roll_deg), else, with the body model on, a roll that keeps the two hands, their wrist cameras
        included, and the tower apart (the jaws may touch) while turning the jaw line as little as possible
        from the solver's choice (the jaws meet the thing as usual). Each camera sits on the back of its hand
        and the two arms are the same build, so at the same roll both cameras point the same way and one of
        them faces the other hand; a roll near the end of its range turns that camera away with the jaw line
        almost unchanged. Without the body model: None (the solver's choice)."""
        rolls = {hand: call.get(f"{hand}_roll_deg") for hand in HANDS}
        free = [hand for hand in HANDS if rolls[hand] is None]
        if real_arm.BODY_MARGIN_MM is None or not free:
            return rolls
        tilt = call.get("max_tilt_deg", 70)
        cache = {}

        def pose(hand, roll, k=0):
            if (hand, roll, k) not in cache:
                try:
                    arm, q, _, err, _ = self._solve_sub({"hand": hand, "skill": "move_to", "xyz_mm": list(poses[k][0][hand]),
                                                         "roll_deg": roll, "max_tilt_deg": tilt})
                except real_arm.Unreachable:
                    cache[hand, roll, k] = (None, roll)
                else:
                    body = None if err > 5 else real_arm.body_model.arm_body(hand, [q[j] for j in real_arm.ARM], 0.0)
                    cache[hand, roll, k] = (body, q["wrist_roll"])
            return cache[hand, roll, k]

        tower_body = real_arm.body_model.tower_body()
        ignore_jaws = lambda pa, pb: -1e3 if pa in real_arm.body_model.JAWS and pb in real_arm.body_model.JAWS else 0.0
        usual = {hand: pose(hand, rolls[hand])[1] for hand in HANDS}
        if any(usual[hand] is None for hand in HANDS):
            return rolls

        def score(chosen):
            total = 0.0
            for k, (_, weight) in enumerate(poses):
                (A, ra), (B, rb) = (pose(hand, chosen[hand], k) for hand in HANDS)
                if A is None or B is None:
                    return -np.inf
                pairs = (real_arm._worst([(A, B)], ignore_jaws),
                         real_arm._worst([(A, tower_body), (B, tower_body)], lambda *_: 0.0))
                spare = min(c["gap_mm"] - c["need_mm"] for c in pairs) - real_arm.BODY_MARGIN_MM
                total += weight * min(spare, 10.0)     # room beyond 10 mm past the margin earns nothing more
            (_, ra), (_, rb) = (pose(hand, chosen[hand]) for hand in HANDS)
            turned = 0.0
            for hand, roll in zip(HANDS, (ra, rb)):
                d = abs(roll - usual[hand]) % 180
                turned += min(d, 180 - d)                # the jaw line, either way round
            return total - 0.1 * turned

        candidates = {}
        for hand in free:
            low, high = self.arms[hand].limits()["wrist_roll"]                 # the arm's range and the model's
            low = max(low, float(np.degrees(real_arm.kin._LIMITS[4, 0]))) + real_arm.LIMIT_MARGIN_DEG + 1
            high = min(high, float(np.degrees(real_arm.kin._LIMITS[4, 1]))) - real_arm.LIMIT_MARGIN_DEG - 1
            candidates[hand] = [None, round(low, 1), round(high, 1)] + \
                [float(r) for r in np.arange(-150, 151, 15) if low <= r <= high]
        chosen = dict(rolls)
        best = score(chosen)
        for _ in range(2):                             # each hand in turn, the other held
            for hand in free:
                for roll in candidates[hand]:
                    trial = {**chosen, hand: roll}
                    value = score(trial)
                    if value > best + 0.5:
                        chosen, best = trial, value
        return chosen

    def _together(self, subs, name, *, hand_gap_mm=None, integrate=True):
        """Both hands' sub-calls as one simultaneous move. integrate=False: settle without growing the load
        offsets, so a hand pressing on something lags (feeling for contact) instead of pushing harder."""
        solved = [self._solve_sub(sub) for sub in subs]
        real_arm.move_together([(arm, q) for arm, q, *_ in solved], hand_gap_mm=hand_gap_mm)
        facts = {arm.hand: arm.facts(*arm.settle(integrate=integrate), err, tilt, target)
                 for arm, q, target, err, tilt in solved}
        return facts

    def together(self, call):
        """Both arms at once: each sub-call is move_to, hover, move_by or joints for one hand."""
        facts = self._together(call["calls"], "together")
        facts["photos"] = self.snap("together")
        stuck = [hand for hand, f in facts.items() if isinstance(f, dict) and f.get("arrived") is False]
        if stuck:
            return failure("blocked", f"Stopped short: {stuck}.", **facts)
        return success(**facts)

    def handover(self, call):
        """Pass a held thing from one hand to the other through the table: the giver sets it down at the
        point, lifts away, and the receiver grasps it there."""
        giver, receiver = self.arm(call, "from"), self.arm(call, "to")
        if not giver.holding:
            return failure("precondition_failed", f"The {giver.hand} hand is not holding anything.")
        h = float(call.get("height_mm", 20))
        put = self.place({**call, "hand": giver.hand, "height_mm": 0, "above_mm": h + 15, "lower_mm": 0,
                          "roll_deg": call.get("from_roll_deg")})
        if not put["ok"]:
            return put
        away = self.retreat({"hand": giver.hand, "up_mm": 40, "back_mm": 80})
        take = self.grasp({**call, "hand": receiver.hand, "roll_deg": call.get("to_roll_deg"), "height_mm": h})
        return success(placed=put, giver_away=away, received=take) if take["ok"] else take

    def two_hand_grasp(self, call):
        """Hold one wide thing between both hands: closed jaws come down 30 mm outside its two ends (span_mm apart
        along axis_deg in the table frame, 0 = left to right in the tower picture; the left hand takes the -axis_deg
        end), squeeze to squeeze_mm (12) inside each end, and lift lift_mm (50; at least until the jaws are above its
        top). Held only if both hands still press inward after the lift, by similar amounts, with their tips above
        its resting top; else missed (it stayed down or slid), or hold_unconfirmed if they press but lower down.
        It does not feel for the ends as hold_between does, so the point and span_mm must be right."""
        left, right = self.arms.get("left"), self.arms.get("right")
        if left is None or right is None:
            raise ValueError("two_hand_grasp needs both hands in the batch.")
        h, ground = self.ground(call)
        axis_deg = float(call.get("axis_deg", 0))
        axis = np.array([np.cos(np.radians(axis_deg)), -np.sin(np.radians(axis_deg)), 0.0])   # table frame -> board
        half = float(call["span_mm"]) / 2
        contact = float(call.get("contact_mm") or max(min(h / 2, 25.0), 8.0))
        squeeze = float(call.get("squeeze_mm", 12))
        lift = float(call.get("lift_mm", 50))
        ends = {"left": ground - axis * (half + 30), "right": ground + axis * (half + 30)}
        inner = {"left": ground - axis * (half - squeeze), "right": ground + axis * (half - squeeze)}
        roll = self._clear_rolls([({hand: tower.above_table(inner[hand], contact) for hand in HANDS}, 1.0)], call)
        for arm in (left, right):
            arm.close()
            arm.holding = False

        def both(points, name, height, integrate=True):
            subs = [{"hand": hand, "skill": "move_to", "xyz_mm": tower.above_table(points[hand], height).tolist(),
                     "roll_deg": roll[hand], "max_tilt_deg": call.get("max_tilt_deg", 70)} for hand in HANDS]
            return self._together(subs, name, hand_gap_mm=HAND_GAP_MM, integrate=integrate)

        sign = {"left": -1.0, "right": 1.0}

        def short(hand, out_mm):
            """How far (mm) the hand's tip stops short of its goal out_mm from the middle, along the axis toward
            the middle (negative: past it)."""
            return float(sign[hand] * ((self.arms[hand].tip_board_mm() - ground) @ axis)) - out_mm

        steps = dict(above=both(ends, "above", h + 50), down=both(ends, "down", contact))
        free = {hand: short(hand, half + 30) for hand in HANDS}   # in free air outside its end: each hand's baseline
        # The squeeze and the lift settle without growing the load offsets, as in hold_between: a hand pressing on
        # the thing then stays short of its goal (the evidence of a hold) instead of pushing ever harder, and does
        # not swing inward past its goal when the thing is gone (twin, 2026-12-15: a 20-degree pan offset grown
        # while shoving a flat thing sent a hand about 100 mm past its goal once the thing fell away).
        steps["squeeze"] = both(inner, "squeeze", contact, integrate=False)
        squeezed = {hand: round(short(hand, half - squeeze) - free[hand], 1) for hand in HANDS}
        # Lift until the closed jaws are above the thing's top: if they still press inward, it came with them.
        for margin in (30.0, 15.0, 0.0):                 # aim well above the top: loaded arms sag; lower if out of reach
            try:
                steps["lift"] = both(inner, "lift", contact + max(lift, h - contact + margin), integrate=False)
                break
            except real_arm.Unreachable:
                continue
        else:
            return failure("unreachable", "Squeezed between the hands, but neither hand can lift that high here. Lower "
                           "lift_mm, or hold it somewhere the arms reach higher.", photos=self.snap("two-hand-grasp"),
                           squeeze_lag_mm=squeezed, **steps)
        pressing = {hand: round(short(hand, half - squeeze) - free[hand], 1) for hand in HANDS}
        tip_h = {hand: round(tower.height_above_table(self.arms[hand].tip_board_mm()), 1) for hand in HANDS}
        # Held: after the lift both hands still stop short of their squeeze points (along the axis, beyond their
        # free-air error), by similar amounts, and by most of what the squeeze left them short: the thing keeps
        # them apart as it did on the table. The whole tip error is not enough: a hand stopped by something else,
        # or slow to follow, reads as lag too (twin, 2026-12-15: after an earlier grasp one hand shoved a flat thing
        # aside, the other stopped outside its end, and both lagged in free air above it while it stayed down).
        # Nor is a few mm: a gentle settle ends up to about 5 mm off its goal in free air (a 25 mm squeeze on a
        # 250 g flat thing left 31-34 mm when squeezed and 3.3-3.7 mm after the lift; real holds kept 75-100%).
        pressed = (all(pressing[hand] >= max(5.0, 0.5 * squeezed[hand]) for hand in HANDS)
                   and min(pressing.values()) >= 0.3 * max(pressing.values()))
        # Above its top: then the jaws cannot be pressing on the thing where it was standing, so it came along.
        clear = all(v > h + 5 for v in tip_h.values())
        # Pressing on each other is not holding, as in hold_between: hands that meet before they reach the thing
        # lag against each other just as they would against it (twin, 2026-12-15, before the clear rolls: on a bare
        # table with span_mm 80-120, and on a 70 mm thing that never rose).
        touching = self._hands_gap()
        on_each_other = touching is not None and touching["gap_mm"] <= HANDS_TOUCH_MM
        for arm in (left, right):
            arm.holding = pressed and not on_each_other
            arm.held_by = "two_hand"
        facts = dict(squeeze_lag_mm=squeezed, pressing_after_lift_mm=pressing, jaw_tip_height_mm=tip_h,
                     hands_gap_mm=touching and touching["gap_mm"], photos=self.snap("two-hand-grasp"), **steps)
        if not pressed:
            return failure("missed", f"After the lift the hands do not both press on the thing (inward lag {pressing} mm, "
                           f"{squeezed} mm when squeezed): it stayed down or slid. Centre the span on the thing and "
                           "check span_mm and axis_deg (locate), or use hold_between, which feels for its ends.", **facts)
        if on_each_other:
            return failure("hold_unconfirmed", f"The hands press on each other, not only on the thing: the {touching['a']} "
                           f"touches the {touching['b']}. It may still be standing. Look (changes or the photos); a thing "
                           "this narrow may need one hand (grasp) instead.", **facts)
        if not clear:
            return failure("hold_unconfirmed", f"The hands press, but their tips reached only {tip_h} mm above the table "
                           f"and the thing's top is at {h:.0f} mm, so it may still be standing. Look (changes or the "
                           "photos) before carrying.", **facts)
        return success(**facts)

    def hold_between(self, call):
        """Hold one wide or soft thing between both hands, feeling for it: closed jaws come down outside its
        two ends (width_mm along axis_deg, table frame), step inward until each hand feels it (it stops
        following: lag), squeeze squeeze_mm (20) past that, and lift lift_mm (50; at least until the jaws are
        above its top): both hands still pressing inward with their tips above its resting top means it came
        with them (else hold_unconfirmed). hands: which
        hand takes the end at -axis_deg (default: the nearer one). Reports hands_apart_at_contact_mm (the jaw
        tips' distance where each hand felt it: the thing's width plus the hands' own thickness, more on tall
        things, where the gripper body touches first). Fails no_contact if the hands close without feeling anything, missed if
        the thing slips out on the lift. two_hand_place puts it down."""
        left, right = self.arms.get("left"), self.arms.get("right")
        if left is None or right is None:
            raise ValueError("hold_between needs both hands in the batch.")
        h, ground = self.ground(call)
        axis_deg = float(call.get("axis_deg", 0))
        axis = np.array([np.cos(np.radians(axis_deg)), -np.sin(np.radians(axis_deg)), 0.0])   # table frame -> board
        half = float(call.get("width_mm") or call.get("span_mm")) / 2
        contact = float(call.get("contact_mm") or np.clip(h / 2, 8.0, 40.0))
        squeeze, lift = float(call.get("squeeze_mm", 20)), float(call.get("lift_mm", 50))
        step, feel = float(call.get("step_mm", 3)), float(call.get("feel_mm", 4))
        hands = call.get("hands")
        if not hands:                                    # the hand whose base is nearer takes the -axis end
            near = lambda hand: np.linalg.norm(self.arms[hand].frames.board_from_base[:3, 3][:2] - (ground - axis * half)[:2])
            hands = sorted(HANDS, key=near)
        first, second = hands[0], hands[1]
        sign = {first: -1.0, second: 1.0}

        def at(offset, height):
            """Each hand's point: offset mm inside its end (negative: outside), at height above the table."""
            return {hand: tower.above_table(ground + sign[hand] * axis * (half - offset[hand]), height) for hand in HANDS}

        # Wrist rolls that keep the hands and their cameras apart where they meet the thing (its two ends) and,
        # less heavily, where the squeeze aims past them.
        deepest = half - HAND_GAP_MM / 2 - 2             # never closer to the middle than this
        rolls = self._clear_rolls([(at({hand: 0.0 for hand in HANDS}, contact), 1.0),
                                   (at({hand: min(squeeze, deepest) for hand in HANDS}, contact), 0.5)], call)

        def both(points, name, integrate=True):
            subs = [{"hand": hand, "skill": "move_to", "xyz_mm": points[hand].tolist(),
                     "roll_deg": rolls[hand], "max_tilt_deg": call.get("max_tilt_deg", 70)}
                    for hand in HANDS]
            return self._together(subs, name, hand_gap_mm=HAND_GAP_MM, integrate=integrate)

        out = {hand: -30.0 for hand in HANDS}            # start 30 mm outside each end
        # Clearance of where the hands will work, before anything moves (the jaws included).
        for height in (h + 50, contact):
            plan = [self._solve_sub({"hand": hand, "skill": "move_to", "xyz_mm": p.tolist(), "max_tilt_deg": 70,
                                     "roll_deg": rolls[hand]})
                    for hand, p in at(out, height).items()]
            real_arm.check_pair_clear([(arm, q) for arm, q, *_ in plan], HAND_GAP_MM)
        if real_arm.BODY_MARGIN_MM is not None:          # how far in the hands may be sent: refuse now, not halfway
            room = self._hold_depth(at, (contact, contact + max(lift, h - contact + 15.0)), rolls, deepest)
            if room["depth_mm"] < 0:
                c = room["closest"]
                raise real_arm.Blocked(f"Not moved: where the hands would meet the thing's ends, the {c['a']} would come "
                                       f"within {max(c['gap_mm'], 0):.0f} mm of the {c['b']} (clearance "
                                       f"{c['need_mm']:.0f} mm). It may be too narrow to hold between both hands here: "
                                       "take it with one hand (grasp), or try another axis_deg.")
            deepest = min(deepest, room["depth_mm"])
        for arm in (left, right):
            arm.close()
            arm.holding = False
        steps = dict(above=both(at(out, h + 50), "above"), down=both(at(out, contact), "down"))
        touched, offset, free = {}, dict(out), {}
        limit = deepest                                  # never closer to the middle than this

        def held_back(hand):
            """How far (mm) the hand's tip is short of its goal along the axis, toward the middle."""
            tip = self.arms[hand].tip_board_mm()
            return float(abs((tip - ground) @ axis)) - (half - offset[hand])

        while len(touched) < 2:
            moving = [hand for hand in HANDS if hand not in touched]
            if all(offset[hand] + step > limit for hand in moving):
                break
            for hand in moving:
                offset[hand] = min(offset[hand] + step, limit)
            both(at(offset, contact), "feel", integrate=False)
            for hand in moving:
                lag = held_back(hand)
                free.setdefault(hand, lag)               # the first step is in free air: its lag is the baseline
                if lag - free[hand] >= feel:
                    touched[hand] = offset[hand] - (lag - free[hand])   # where its surface stopped the hand
        if len(touched) < 2:
            both(at(out, contact), "back")
            return failure("no_contact", f"The hands closed to {2 * (half - max(offset.values())):.0f} mm apart without "
                           f"feeling the thing ({', '.join(touched) or 'neither hand'} felt it). Check the point, the "
                           "width and axis_deg (locate), or the height (contact_mm).", photos=self.snap("hold-between"),
                           **steps)
        held_at = {hand: min(touched[hand] + squeeze, limit) for hand in HANDS}   # within the room the arms allow
        offset = dict(held_at)
        # A gentle squeeze: settling without growing the load offsets. Growing them (the arms' usual push) made one
        # hand shove the thing into the other in the twin; more grip comes from a larger squeeze_mm.
        steps["squeeze"] = both(at(held_at, contact), "squeeze", integrate=False)
        squeezed = {hand: round(held_back(hand) - free[hand], 1) for hand in HANDS}
        # Lift until the closed jaws are above the thing's top: if they still press inward, it came with them.
        for margin in (30.0, 15.0, 0.0):                 # aim well above the top: loaded arms sag; lower if out of reach
            rise = max(lift, h - contact + margin)
            try:
                steps["lift"] = both(at(held_at, contact + rise), "lift", integrate=False)
                break
            except real_arm.Unreachable:
                continue
        else:
            return failure("unreachable", "Holding between the hands, but neither hand can lift that high here. Lower "
                           "lift_mm, or hold it somewhere the arms reach higher.", photos=self.snap("hold-between"),
                           **steps)
        pressing = {hand: round(held_back(hand) - free[hand], 1) for hand in HANDS}
        tip_h = {hand: round(tower.height_above_table(self.arms[hand].tip_board_mm()), 1) for hand in HANDS}
        # Pressing: both hands still press inward, by similar amounts (a thing held between them balances; one
        # hand far short and the other barely pressing is a hand that could not get there).
        pressed = all(v >= 3.0 for v in pressing.values()) and min(pressing.values()) >= 0.3 * max(pressing.values())
        # Above its top: then the jaws cannot be pressing on the thing where it was standing, so it came along.
        clear = all(v > h + 5 for v in tip_h.values())
        # Pressing on each other is not holding: a thing narrower than the hands' own thickness, or a hand whose
        # wrist camera meets the other hand, makes the hands lag against each other (twin, 2026-12-14: under the
        # stick keep-out, 60 mm and 45 mm things read as held while the right wrist camera pressed on the left
        # wrist and the thing never rose).
        touching = self._hands_gap()
        on_each_other = touching is not None and touching["gap_mm"] <= HANDS_TOUCH_MM
        held = pressed and clear and not on_each_other
        for arm in (left, right):
            arm.holding = pressed and not on_each_other
            arm.held_by = "two_hand"
        facts = dict(hands={"at_minus_axis": first, "at_plus_axis": second},
                     hands_gap_mm=touching and touching["gap_mm"],
                     hands_apart_at_contact_mm=round(2 * half - sum(touched.values()), 1),
                     felt_at_mm={hand: round(v, 1) for hand, v in touched.items()}, squeeze_lag_mm=squeezed,
                     pressing_after_lift_mm=pressing, jaw_tip_height_mm=tip_h, photos=self.snap("hold-between"),
                     **steps)
        if not pressed:
            return failure("missed", f"After the lift the hands do not both press on the thing (inward lag {pressing} mm, "
                           f"{squeezed} mm when squeezed): it stayed down or slid. Squeeze more (squeeze_mm), hold it "
                           "lower (contact_mm), or check the width and axis (locate).", **facts)
        if on_each_other:
            return failure("hold_unconfirmed", f"The hands press on each other, not only on the thing: the {touching['a']} "
                           f"touches the {touching['b']}. It may still be standing. Look (changes or the photos); a thing "
                           "this narrow may need one hand (grasp) instead.", **facts)
        if not clear:
            return failure("hold_unconfirmed", f"The hands press, but their tips reached only {tip_h} mm above the table "
                           f"and the thing's top is at {h:.0f} mm, so it may still be standing. Look (changes or the "
                           "photos) before carrying.", **facts)
        return success(**facts)

    def two_hand_place(self, call):
        """Carry a thing held between both hands to a point, lower it and let go (hands move apart and up)."""
        left, right = self.arms.get("left"), self.arms.get("right")
        if left is None or right is None:
            raise ValueError("two_hand_place needs both hands in the batch.")
        h, ground = self.ground(call)
        here = {hand: self.arms[hand].tip_board_mm(self.arms[hand].goal) for hand in HANDS}
        centre = (here["left"] + here["right"]) / 2
        shift = ground - tower.on_table(centre)
        carry_h = tower.height_above_table(centre)
        lower = float(call.get("lower_to_mm", max(h / 2, 10)))

        def both(offset, height, name):
            subs = []
            for hand in HANDS:
                point = tower.above_table(tower.on_table(here[hand] + shift + offset[hand]), height)
                subs.append({"hand": hand, "skill": "move_to", "xyz_mm": point.tolist(), "max_tilt_deg": 70})
            return self._together(subs, name, hand_gap_mm=HAND_GAP_MM)

        zero = {hand: np.zeros(3) for hand in HANDS}
        steps = dict(carry=both(zero, carry_h, "carry"), lowered=both(zero, lower, "lower"))
        apart = {hand: (here[hand] - centre) / max(np.linalg.norm(here[hand] - centre), 1e-9) * 30 for hand in HANDS}
        steps["release"] = both(apart, lower, "release")
        steps["up"] = both(apart, lower + 60, "up")
        for arm in (left, right):
            arm.holding = False
        return success(photos=self.snap("two-hand-place"), **steps)

    def sense(self, call):
        """Joints, load offsets, lag, holding and grip (measured now), currents, gripper and fingertip
        point (plus motor temperatures and loads)."""
        arm = self.arm(call)
        return success(**arm.sense())

    def calibrate_tip(self, call):
        """Measure where the real fingertips are: come down over a bare table spot until they touch.
        Saves nothing when the touch cannot have been the table: the hand stopped on its way over the spot,
        or it touched something well above where the table should be (2026-12-15: a touch on the side of a
        book stack, 41 mm up, was saved and left the right fingertip estimate 48 mm wrong)."""
        arm = self.arm(call)
        above = float(call.get("above_mm", 40))
        spot = self._target({**call, "height_mm": 0, "above_mm": above})
        first = arm.reach(spot, **self._opts(call))
        old = arm.tip_below_tool_mm
        if not first["arrived"]:
            arm.hold_here()                                   # stop pressing on whatever is in the way
            return failure("blocked", f"The hand stopped on its way over the spot (joints off by {first['off_deg']}): "
                           f"something is in the way. Nothing was measured or saved; the fingertip estimate stays "
                           f"{old:.1f} mm. Choose bare table clear of tall things, after recover if the hand is "
                           "touching something.", stage="reach", reach=first, photos=self.snap(f"{arm.hand}-calibrate-tip"))
        # On 2026-12-12 the real table was 30-35 mm below the calibrated plane, so look well past it.
        reach = float(call.get("max_mm", above + 80))
        probe = arm.descend_until_contact(max_mm=reach, fast_mm=fast_part(above), **self._opts(call))
        if not probe["contact"]:
            return failure("no_contact", f"No table contact within {reach:.0f} mm below the spot: the table may be "
                           "lower than calculated, or the spot is not bare table. Try a larger max_mm or another spot." +
                           held_at_end(probe), probe=probe)
        high = above - probe["travelled_mm"]                 # how far above the expected table it touched
        if high > CALIBRATE_HIGH_MM:
            here = arm.tip_board_mm(arm.goal)
            lift = arm.straight(here, here - 40 * tower.down(), **self._opts(call))
            return failure("landed_on_top", f"It touched something about {high:.0f} mm above where the table should be "
                           f"(after {probe['travelled_mm']:.0f} mm of its {above:.0f} mm descent), so not the table: the "
                           f"spot is not bare, or a neighbour was under the jaw. Nothing was saved; the fingertip estimate "
                           f"stays {old:.1f} mm. Touch bare table farther from anything taller. If the estimate itself "
                           "is far off, set_tip back to this arm's last good value first.", stage="descend",
                           probe=probe, touched_above_table_mm=round(high, 1), risen=lift,
                           photos=self.snap(f"{arm.hand}-calibrate-tip"))
        tool_height = tower.height_above_table(np.asarray(probe["contact_board_mm"]) - old * tower.down())
        arm.save_tip(tool_height, f"calibrate_tip at {np.round(probe['contact_board_mm'], 1).tolist()}")
        lift = arm.straight(arm.tip_board_mm(arm.goal), arm.tip_board_mm(arm.goal) - 40 * tower.down(),
                            **self._opts(call))
        return success(tip_below_tool_mm=round(arm.tip_below_tool_mm, 1), previous=old,
                       change_mm=round(arm.tip_below_tool_mm - old, 1), probe=probe, risen=lift,
                       photos=self.snap(f"{arm.hand}-calibrate-tip"))

    def table_survey(self, call):
        """Touch bare table at several spots ({"points": [{px} or {xyz_mm}, ...]}, 3 or more, 6+ better) and
        fit the plane they lie on against the calibrated table: each spot's height error, the mean offset,
        the tilt and how flat it is. Measures without any saved correction. save: true keeps the plane as
        this arm's table correction (heights then match the real table); calibrate_tip or set_tip drop it."""
        arm = self.arm(call)
        points = call.get("points") or []
        if len(points) < 3:
            raise ValueError("table_survey needs at least 3 bare spots in points (6 or more is better).")
        kept, arm.table_fix = arm.table_fix, None            # measure against the calibrated table itself
        try:
            return self._survey(arm, call, points)
        finally:
            if arm.table_fix is None:
                arm.table_fix = kept

    def _survey(self, arm, call, points):
        rows = []
        for point in points:
            opts = self._opts({**call, **point})
            over = self._target({**point, "height_mm": 0, "above_mm": float(call.get("above_mm", 40))})
            row = dict(point=point)
            try:
                reached = self._transit(arm, over, opts)
            except (real_arm.Blocked, real_arm.Unreachable) as error:   # e.g. the keep-out: skip this spot
                row["error"] = str(error)
                rows.append(row)
                continue
            if not reached["arrived"]:
                row["error"] = f"blocked on the way: joints off by {reached.get('off_deg')}"
            else:
                probe = arm.descend_until_contact(max_mm=float(call.get("max_mm", 80)),
                                                  fast_mm=fast_part(call.get("above_mm", 40)), **opts)
                if probe["contact"]:
                    touched = np.asarray(probe["contact_board_mm"], float)
                    q = arm.read()
                    row.update(contact_board_mm=np.round(touched, 1).tolist(),
                               height_above_table_mm=round(float(tower.height_above_table(touched)), 1),
                               joints={j: round(v, 2) for j, v in q.items()})   # to re-check later calibrations
                else:
                    row["error"] = "no contact: the table here is lower than max_mm, or the spot is not bare" + held_at_end(probe)
                here = arm.tip_board_mm(arm.goal)
                arm.straight(here, here - 40 * tower.down(), **opts)
            rows.append(row)
        touched = [r for r in rows if "height_above_table_mm" in r]
        if len(touched) < 3:
            return failure("no_contact", f"Only {len(touched)} of {len(rows)} spots were touched; a plane needs 3.",
                           spots=rows, photos=self.snap(f"{arm.hand}-table-survey"))
        fit = table_plane.fit([r["contact_board_mm"][:2] for r in touched], [r["height_above_table_mm"] for r in touched])
        saved = arm.save_table_fix(fit, touched, "table_survey") if call.get("save") else None
        return success(plane=fit, saved=bool(saved), spots=rows, tip_below_tool_mm=round(arm.tip_below_tool_mm, 1),
                       reads=("height_above_table_mm is where the fingertips stopped, against the calibrated table, with "
                              "the current fingertip estimate: a table that matches reads near 0 everywhere. offset_mm "
                              "mixes a table offset with the fingertip estimate's error; tilt_deg and rms_mm are the "
                              "table's own."), photos=self.snap(f"{arm.hand}-table-survey"))

    def set_tip(self, call):
        """Set tip_below_tool_mm by hand."""
        arm = self.arm(call)
        arm.save_tip(float(call["tip_below_tool_mm"]), "set by the run-time model")
        return success(tip_below_tool_mm=arm.tip_below_tool_mm)

    def recover(self, call):
        """After a stall: hold where the arm is, optionally let go, lift clear and go to the raised pose."""
        arm = self.arm(call)
        held = arm.hold_here()
        if call.get("open", False):
            arm.open(60)
        facts = dict(held=held)
        try:
            here = arm.tip_board_mm(arm.goal)
            facts["lift"] = arm.straight(here, here - float(call.get("lift_mm", 50)) * tower.down(), max_tilt_deg=80)
        except real_arm.Unreachable as error:
            facts["lift"] = str(error)
        q = arm.read()
        arrived, off = arm.move({**arm.wave.RAISED, "shoulder_pan": q["shoulder_pan"]})
        return self._result(arm, dict(arrived=arrived, off_deg=off, **facts), "recover")

    def wait(self, call):
        """Pause s seconds (at most 10)."""
        real_arm.CLOCK.sleep(min(float(call.get("s", 1)), 10))
        return success(waited_s=call.get("s", 1))

    def fold(self, call):
        """Fold the arm and switch its motors off."""
        arm = self.arm(call)
        arm.fold()
        return success(folded=arm.is_folded())


# Tool levels, for comparing how much harness a run-time model needs. Each level is a superset of the
# one before. raw: joint angles, the jaw and the cameras, no inverse kinematics. cartesian: adds
# fingertip moves to points, contact sensing and fingertip calibration. skills: adds grasp, place,
# push and the two-hand skills.
_RAW = ("joints", "gripper", "open", "close", "empty_close", "photo", "sense", "wait", "fold")
_CARTESIAN = _RAW + ("move_to", "hover", "path", "move_by", "lift", "lower", "retreat", "descend", "turn_wrist",
                     "together", "calibrate_tip", "table_survey", "set_tip", "recover")
TOOL_LEVELS = {"raw": _RAW, "cartesian": _CARTESIAN, "skills": Bench.SKILLS}
LEVEL_COMMANDS = {"raw": {"look", "state", "run", "fold", "skills", "cameras"}}
LEVEL_COMMANDS["cartesian"] = LEVEL_COMMANDS["raw"] | {"where", "locate", "changes"}
LEVEL_COMMANDS["skills"] = LEVEL_COMMANDS["cartesian"]
# code: the model writes its own tools against so101.py (harness/arm_server.py holds the station for the trial),
# so no bench command is the model's; the launcher's own looks and folds still pass (BENCH_GRADER).
TOOL_LEVELS["code"] = ()
LEVEL_COMMANDS["code"] = set()


def skills(station, args):
    """The skills available at this tool level, with each one's short description."""
    level = args.tools
    out = {}
    for name in TOOL_LEVELS[level]:
        doc = (getattr(Bench, name).__doc__ or "").strip().split("\n\n")[0]
        out[name] = " ".join(doc.split())
    print(json.dumps(dict(tool_level=level, commands=sorted(LEVEL_COMMANDS[level]), skills=out), indent=1))
    return out


POINT_SIZES = {"px": 2, "to_px": 2, "wrist_px": 2, "xyz_mm": 3, "to_xyz_mm": 3}


def _check_points(call):
    """A point of the wrong size is refused with a plain reason before anything moves (a model that sent
    xyz_mm as [x, y] used to get a matrix error it could not act on)."""
    for key, size in POINT_SIZES.items():
        if key not in call:
            continue
        value = call[key]
        if not (isinstance(value, (list, tuple)) and len(value) == size
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)):
            what = ("a pixel [u, v]" if size == 2 else
                    "board millimetres [x, y, z] (with height_mm, give any z: the point is taken on the table under it)")
            raise ValueError(f"{key} must be {size} numbers: {what}. Got {value!r}. Nothing moved.")
    for inner in [*call.get("points", []), *call.get("calls", [])]:
        if isinstance(inner, dict):
            _check_points(inner)


def _hands_in(calls, default):
    hands = set()
    for call in calls:
        if call.get("skill") in ("two_hand_grasp", "hold_between", "two_hand_place"):
            hands |= set(HANDS)
        if call.get("skill") == "handover":
            hands |= {call.get("from", default), call.get("to", default)}
        hands.add(call.get("hand", default))
        hands |= {s.get("hand", default) for s in call.get("calls", [])}
    return hands


def _moved(arms, goals_before):
    """Did any joint or jaw goal change during the call (more than half a degree)?"""
    for hand, arm in arms.items():
        before = goals_before.get(hand, {})
        if any(abs(float(v) - float(before.get(j, v))) > 0.5 for j, v in (arm.goal or {}).items()):
            return True
    return False


def _keep_out(arms, backend):
    """For each arm, the other arm's joint goals (and gripper): live if it is in this batch, else its saved
    goal (holding up between batches), else folded."""
    def others_of(hand):
        def others():
            out = {}
            for other in HANDS:
                if other == hand:
                    continue
                if other in arms and arms[other].goal is not None:
                    q = arms[other].goal
                else:
                    saved = backend.state_dir / f"{other}.json"
                    goal = json.loads(saved.read_text()).get("goal") if saved.exists() else None
                    q = goal or {"shoulder_pan": 0.0, "wrist_roll": 0.0, "gripper": 0.0, **backend.wave.FOLDED}  # fold shuts the jaw
                out[other] = dict(q)
            return out
        return others
    return others_of


def _holds(arms):
    """Each hand's measured hold (the remembered one where the bus cannot be read)."""
    out = {}
    for hand, arm in arms.items():
        try:
            out[hand] = arm.still_holding()
        except Exception:  # noqa: BLE001
            out[hand] = arm.holding
    return out


def _dropped(bench, arms, was_holding, skill, result):
    """After every call: a hand that held something before it and has let go fails the call, whatever
    the call was (a carry by move_to or together, a turn of the wrist), so no drop goes unreported."""
    for hand, arm in arms.items():
        if was_holding.get(hand) and arm.holding:
            grip = arm.grip()
            if not arm.still_holding(grip):
                arm.holding = False
                arm.grip_offset_mm = 0.0
                state = {"open": "sits where it was sent, with nothing holding it open",
                         "empty": "closed as far as on nothing"}.get(grip["verdict"], "closed past where it first gripped")
                return failure("slipped", f"The {hand} hand let go during {skill}: the jaw reads {grip['gripper']} and "
                               f"{state} (its empty close is {grip['empty_close_at']}). The thing fell out; look for it "
                               "in the photos.", stage=f"carry ({skill})", grip=grip, call=result["measurements"],
                               photos=bench.snap(f"{hand}-dropped"))
    return result


def run(station, args):
    calls = json.loads(args.calls)
    calls = [calls] if isinstance(calls, dict) else calls
    hands = _hands_in(calls, args.hand)
    folder = station.folder("run")
    (folder / "calls.json").write_text(json.dumps(dict(default_hand=args.hand, calls=calls, speed=args.speed), indent=1))
    allowed = TOOL_LEVELS[args.tools]
    refused = [c.get("skill") for c in calls if c.get("skill") not in allowed]
    if refused:   # checked before anything is switched on, so a refused batch moves nothing
        known = [s for s in refused if s in Bench.SKILLS]
        reason = (f"precondition_failed: {refused} not available at tool level {args.tools!r}" if known else
                  f"precondition_failed: unknown skill {refused}") + f". Skills: {', '.join(allowed)}. Nothing moved."
        log = [dict(call=c, result=dict(failure(*reason.split(": ", 1)), status="refused"))
               for c in calls if c.get("skill") in refused][:1]
        print(json.dumps(log[0]))
        (folder / "log.json").write_text(json.dumps(plain(dict(station=station.kind, log=log)), indent=1))
        return log
    for number, call in enumerate(calls, start=1):   # malformed points: the whole batch is refused before any arm
        try:                                          # is switched on (a refused batch used to raise the arms first)
            _check_points(call)
        except ValueError as error:
            log = [dict(call=call, result=dict(failure("precondition_failed", f"call {number}: {error}",
                                                       stage=call.get("skill")), status="refused"))]
            print(json.dumps(log[0]))
            (folder / "log.json").write_text(json.dumps(plain(dict(station=station.kind, log=log)), indent=1))
            return log
    cams = station.cameras(args)
    arms, log = {}, []
    bench = Bench(arms, cams, folder, args.hand)
    try:
        others_of = _keep_out(arms, station.backend)
        for hand in sorted(hands):
            arm = station.arm(hand, args.speed)
            arm.__enter__()
            arm.others = others_of(hand)
            arms[hand] = arm
        bench.snap("before")
        for hand, arm in arms.items():
            arm.power_on(check=not args.no_check)
            arm.raise_up()
            print(f"{hand} arm: {'still up from the last run: carried on from there' if arm.continued else 'switched on and raised'}.")
            if not arm.continued and arm.empty_grip is None:   # once per session, with the jaw shut from folding
                try:
                    print(f"{hand} jaw: empty close at {arm.measure_empty_grip()['reading']}.")
                except ValueError as error:
                    print(f"{hand} jaw: empty close not measured: {error}")
        for number, call in enumerate(calls, start=1):
            skill = call.get("skill")
            speed = call.get("speed")
            was_holding = {hand: arm.holding for hand, arm in arms.items()}
            goals_before = {hand: dict(arm.goal or {}) for hand, arm in arms.items()}
            try:
                allowed = TOOL_LEVELS[args.tools]
                if skill not in allowed:
                    known = "is not available at" if skill in Bench.SKILLS else "is not a skill at"
                    raise ValueError(f"{skill!r} {known} tool level {args.tools!r}. Skills: {', '.join(allowed)}.")
                _check_points(call)
                olds = {hand: arm.step for hand, arm in arms.items()}
                if speed:
                    for arm in arms.values():
                        arm.step = float(speed) * real_arm.TICK_S
                try:
                    result = getattr(bench, skill)(call)
                finally:
                    for hand, arm in arms.items():
                        arm.step = olds[hand]
            except real_arm.Unreachable as error:
                result = failure("unreachable", str(error), stage=skill, holding=_holds(arms))
            except real_arm.Blocked as error:
                result = failure("blocked", f"{error} Try recover.", stage=skill, holding=_holds(arms))
            except (ValueError, KeyError, TypeError) as error:
                result = failure("precondition_failed", f"{type(error).__name__}: {error}", stage=skill)
            if result["ok"]:
                result = _dropped(bench, arms, was_holding, skill, result)
            elif not _moved(arms, goals_before):
                result["status"] = "refused"                   # nothing moved: safe to try something else at once
            if not result["ok"]:
                result.setdefault("failed_stage", skill)
            entry = dict(call=call, result=plain(_keep_traces(result, folder, f"{number:02d}-{skill}")))
            log.append(entry)
            print(json.dumps(entry))
            if not result["ok"]:
                break
        if args.fold:
            for arm in arms.values():
                arm.fold()
    except KeyboardInterrupt:
        print("\nStopped. The motors hold the arms where they are.")
        for arm in arms.values():
            if arm.motors_on:
                arm.hold_here()
    except Exception as error:  # noqa: BLE001 - hold, report
        print(f"Error: {type(error).__name__}: {error}. The motors hold the arms where they are.")
        log.append(dict(error=f"{type(error).__name__}: {error}"))
        for arm in arms.values():
            if arm.motors_on:
                try:
                    arm.hold_here()
                except Exception:  # noqa: BLE001
                    pass
    finally:
        status = {}
        for hand, arm in arms.items():
            try:
                arm.holding = arm.still_holding()          # saved for the next batch: measured, not remembered
                status[hand] = dict(holding=arm.holding, folded=arm.is_folded(),
                                    tip_board_mm=np.round(arm.tip_board_mm(), 1).tolist(),
                                    load_offset_deg={j: round(v, 1) for j, v in arm.bias.items()})
            except Exception as error:  # noqa: BLE001
                status[hand] = str(error)
            arm.__exit__(None, None, None)
        if cams:
            bench.snap("after")
            for cam in cams.values():
                cam.close()
        (folder / "log.json").write_text(json.dumps(plain(dict(station=station.kind, log=log, arms_after=status)), indent=1))
        print(json.dumps(plain(dict(arms_after=status, folder=str(folder)))))
    return log


def fold(station, args):
    for hand in ([args.hand] if args.hand else HANDS):
        arm = station.arm(hand, args.speed)
        with arm:
            if not arm.torque_on():
                print(f"{hand}: motors already off.")
                continue
            arm.power_on()
            try:
                arm.fold()
                print(f"{hand}: folded, motors off.")
            except real_arm.Blocked as error:
                arm.hold_here()
                print(f"{hand}: {error} The motors hold the arm. Try `run` with recover, or hold the arm and power off.")


def _hello(station, args):
    from harness import hello
    return hello.run(station, args)


def _calibrate(station, args):
    from harness import calibrate_station
    return calibrate_station.run(station, args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--twin", action="store_true", help="use the station twin instead of the real arms")
    parser.add_argument("--scene", help="twin scene file (default eval/real_scenes/desk.json)")
    parser.add_argument("--fresh", action="store_true", help="twin: start again from the scene, arms folded")
    parser.add_argument("--twin-state", help="twin: folder for its saved state (default runs/real/twin)")
    parser.add_argument("--max-step", type=float, default=real_arm.MAX_STEP_DEG,
                        help="LeRobot goal cap in degrees (5 stalled the shoulder on 2026-12-12)")
    parser.add_argument("--tools", choices=tuple(TOOL_LEVELS), default="skills",
                        help="tool level (inside a trial, the trial's level applies)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("skills", help="the skills and commands available at this tool level")

    def with_cameras(p):
        for name in ("tower", "left_wrist", "right_wrist"):   # default: the station file's index; -1 skips one
            p.add_argument("--" + name.replace("_", "-"), dest=name, type=int, default=None)

    sub.add_parser("cameras", help="one picture from each camera index (real only)")
    sub.add_parser("state", help="both arms: motors on, folded, joints, fingertip point; nothing moves")
    sub.add_parser("truth", help="twin only: true object poses, for grading")
    with_cameras(sub.add_parser("look", help="tower picture with grid and fingertip marks, plus wrist pictures"))
    p = sub.add_parser("where", help="table point and reach of both hands for a pixel; nothing moves")
    p.add_argument("--px", type=float, nargs=2, required=True)
    p.add_argument("--height-mm", type=float, default=0.0)
    p = sub.add_parser("locate", help="where a thing is (centre, footprint, yaw, height) from the tower picture; nothing moves")
    p.add_argument("--px", type=float, nargs=2, help="a pixel on the thing")
    p.add_argument("--box", type=float, nargs=4, help="x0 y0 x1 y1 around the thing (better than --px)")
    p.add_argument("--height-mm", type=float, help="the thing's top height, if known (else guessed, +-60 mm)")
    with_cameras(p)
    p = sub.add_parser("changes", help="what moved on the table since the trial's start or a --mark; nothing moves")
    p.add_argument("--mark", help="save the tower picture now as a reference with this name (and compare nothing)")
    p.add_argument("--since", help="compare with this mark (default: the trial's start, else the newest mark)")
    p.add_argument("--min-mm", type=float, default=10.0, help="leave out changes smaller than this")
    with_cameras(p)
    p = sub.add_parser("run", help="run a batch of skill calls; arms stay up afterwards")
    p.add_argument("--calls", required=True)
    p.add_argument("--hand", choices=HANDS, default="right", help="hand for calls that name none")
    p.add_argument("--speed", type=float, default=60.0, help="joint speed, degrees per second")
    p.add_argument("--no-check", action="store_true", help="skip the small joint check at a fresh switch-on")
    p.add_argument("--fold", action="store_true", help="fold every arm used and switch it off at the end")
    with_cameras(p)
    p = sub.add_parser("fold", help="fold an arm that is up and switch its motors off")
    p.add_argument("--hand", choices=HANDS)
    p.add_argument("--speed", type=float, default=60.0)
    p = sub.add_parser("hello", help="the arms' hello world: a dance, and with two arms a heart drawn in the air; "
                                     "then fold (the twin films it)")
    p.add_argument("--twin", action="store_true", default=argparse.SUPPRESS, help="say hello in the twin")
    p.add_argument("--hand", choices=HANDS, help="one arm only (it dances; the heart needs two)")
    p.add_argument("--yes", action="store_true", help="real arms: the person has agreed, start without asking")
    p.add_argument("--no-check", action="store_true", help="skip the small joint check at switch-on")
    p.add_argument("--no-video", action="store_true", help="twin: don't film it (much faster)")
    p.add_argument("--dance-only", action="store_true",
                   help="the dance alone, one arm at a time (what hello does before the station is measured)")
    p = sub.add_parser("calibrate", help="measure the station with the calibration sheet: sheet, arm --hand H, save, status")
    p.add_argument("step", choices=("sheet", "arm", "save", "status"))
    p.add_argument("--twin", action="store_true", default=argparse.SUPPRESS, help="practise in the twin")
    p.add_argument("--square-mm", type=float, help="sheet step: one square's size, from a ruler across five squares")
    p.add_argument("--thickness-mm", type=float, default=0.1, help="sheet step: how far the sheet's surface sits above "
                                                                   "the table (paper 0.1; a phone or tablet: its thickness)")
    p.add_argument("--hand", choices=HANDS, help="arm step: which arm")
    p.add_argument("--yes", action="store_true", help="the person has agreed: move or write without asking")
    p.add_argument("--no-check", action="store_true", help="skip the small joint check at switch-on")
    args = parser.parse_args(argv)
    open_trial = trial()
    if open_trial:
        args.tools = open_trial["tools"]
        refused = None
        if args.command == "truth" and not os.environ.get("BENCH_GRADER"):
            refused = "truth is for grading only and is not available during a trial."
        elif args.tools == "code" and not os.environ.get("BENCH_GRADER"):
            refused = "at the code tool level the arms and cameras are reached through so101.py, not ./bench."
        elif args.command not in LEVEL_COMMANDS[args.tools] | {"truth"} and not os.environ.get("BENCH_GRADER"):
            refused = f"{args.command} is not available at tool level {args.tools!r}."
        elif args.command == "run" and open_trial.get("max_calls"):
            used = _calls_used(open_trial["folder"])
            asked = json.loads(args.calls)
            asked = len(asked) if isinstance(asked, list) else 1
            if used + asked > open_trial["max_calls"]:
                refused = (f"the trial's skill-call budget is {open_trial['max_calls']} calls and {used} are used, so "
                           f"{max(0, open_trial['max_calls'] - used)} are left; this batch asks for {asked}. Nothing moved.")
        if refused:
            print(json.dumps(dict(ok=False, status="refused", reason=f"precondition_failed: {refused}")))
            with open(open_trial["folder"] / "events.jsonl", "a") as f:
                f.write(json.dumps(dict(t=round(time.time(), 2), s=0.0, command=args.command, refused=refused)) + "\n")
            return None
    open_session = None if open_trial else session()
    recording = use_session(open_session, getattr(args, "twin", False))
    if not getattr(args, "twin", False) and not open_trial and args.command in ("look", "run") and not recording:
        import sys
        print("The recording has stopped: pictures now come from the cameras directly. ./so101 record stop, then "
              "start again." if open_session and open_session.get("kind") == "real" else
              "Not recording. ./so101 record start films this session, logs every command and the joints, and makes "
              "pictures come back in about a second instead of 7 to 10.", file=sys.stderr)
    if args.command == "hello" and args.twin:
        from harness import hello
        hello.twin_setup(args)        # its own empty-table twin, so a task's table is left as it was
    if args.command == "calibrate" and args.twin:
        from harness import calibrate_station
        calibrate_station.twin_setup(args)   # its own twin: the sheet on an empty table
    station = Station(args)
    if station.twin is not None and getattr(args, "fresh", False) and not open_trial and args.command not in ("hello", "calibrate"):
        _mark_fresh_twin(station, args)
    started = time.time()
    out = None
    try:
        out = dict(cameras=cameras, state=state, look=look, where=where, locate=locate, run=run, fold=fold,
                   truth=truth, skills=skills, changes=changes, hello=_hello,
                   calibrate=_calibrate)[args.command](station, args)
        return out
    finally:
        station.close()
        if open_trial and not os.environ.get("BENCH_GRADER"):
            _log_event(open_trial["folder"], args, started, out, getattr(station, "last_folder", None))
        elif open_session:
            _log_event(open_session["folder"], args, started, out, getattr(station, "last_folder", None),
                       twin=station.twin is not None)


def _calls_used(folder):
    """Skill calls this trial has made so far, from its events.jsonl."""
    path = Path(folder) / "events.jsonl"
    if not path.exists():
        return 0
    return sum(len(json.loads(line).get("results", [])) for line in path.read_text().splitlines() if line.strip())


def _log_event(folder, args, started, out, run_folder, twin=None):
    """One line per bench command in the trial's (or the recording session's) events.jsonl: what was asked,
    what came back, how long."""
    event = dict(t=round(started, 2), s=round(time.time() - started, 2), command=args.command)
    if twin is not None:
        event["twin"] = bool(twin)
    if args.command in ("hello", "calibrate") and isinstance(out, dict):
        event["step"] = getattr(args, "step", None)
        event["ok"] = out.get("ok")
        if out.get("reason"):
            event["reason"] = out["reason"]
    if args.command == "run":
        event["calls"] = [entry.get("call", {}).get("skill") for entry in (out or [])]
        event["results"] = [dict(skill=entry.get("call", {}).get("skill"), ok=entry["result"]["ok"],
                                 status=entry["result"].get("status"), failed_stage=entry["result"].get("failed_stage"),
                                 reason=entry["result"]["reason"]) if "result" in entry else dict(error=entry.get("error"))
                            for entry in (out or [])]
        event["asked"] = len(json.loads(args.calls)) if isinstance(json.loads(args.calls), list) else 1
    if args.command == "where":
        event["px"] = args.px
    if run_folder:
        event["folder"] = str(run_folder)
    with open(Path(folder) / "events.jsonl", "a") as f:
        f.write(json.dumps(plain(event)) + "\n")


if __name__ == "__main__":
    main()
