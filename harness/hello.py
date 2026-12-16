"""`./so101 hello`: the arms' hello world.

Each arm dances: a short, slow routine of joint moves around the raised pose. With two arms they
dance together, then draw a heart in the air, one half each. In the twin it also films itself.

It is a setup check, not a skill: it picks nothing up, and no task needs it. It answers a new
owner's first question: do the arms (or the twin) move the way the kit thinks they do?

On a station that isn't measured yet (its LeRobot motor calibration done, its geometry not), hello is the
dance only, one arm at a time: the kit doesn't know yet where the table, the other arm or the tower are.
The rest waits for the measurement. --dance-only asks for this on any station.

How it stays safe:
- every move goes through the bench's own checks: each joint's calibrated range, the speed cap, and
  the keep-out between the arms (in the twin, the body model, tower included);
- the dance swings each joint a modest amount around the raised pose, inside that arm's own range;
  both arms swing the same way across the table, so the gap between them stays about the same;
- the heart stands upright in the air in front of the arms, its lowest point HEART_LOW_MM above the
  table, where both arms reach and the overhead camera sees. It is a relay: one arm draws its half from the top of the heart down to
  the point and lifts clear, then the other draws from the point back up to the top. Only one arm
  is ever in the middle (drawing both halves at once put a wrist through the other hand's camera
  in the twin);
- the heart is planned before anything moves: an arm that can't reach its half is refused, with
  nothing moved;
- it ends with the arms folded and their motors off.

On the real arms the heart is also a check on the station measurement: both fingertips should pass
through the same two points, the top and the bottom of the heart. Watch them.
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import cv2
import numpy as np

from motion import real_arm
from perception import tower
from world import station as stations

ROOT = Path(__file__).resolve().parents[1]
TWIN_STATE = ROOT / "runs" / "real" / "twin-hello"   # its own twin: hello never disturbs a task's table

SPEED_DEG_S = 40.0          # the dance's joint speed (the bench's default is 60)
DRAW_SPEED_DEG_S = 22.0     # the heart's
PAN_DEG = 25.0              # the dance's swings, around the raised pose
FLEX_DEG = 30.0
ROLL_DEG = 70.0
JAW_OPEN = 60.0
BOW_LIFT_DEG = 15.0
BOW_FLEX_DEG = 35.0
# SAFETY VALUES, the owner's approval 2026-12-16 (chat, "Approve the limits"): the dance on a station whose geometry
# isn't measured. One arm at a time, the other folded; joint moves only, around the raised pose.
ALONE_SPEED_DEG_S = 30.0
ALONE = dict(pan=20.0, flex=30.0, roll=60.0, jaw=JAW_OPEN, bow_lift=10.0, bow_flex=25.0)
FULL = dict(pan=PAN_DEG, flex=FLEX_DEG, roll=ROLL_DEG, jaw=JAW_OPEN, bow_lift=BOW_LIFT_DEG, bow_flex=BOW_FLEX_DEG)
HEART_LOW_MM = 70.0         # the heart's lowest point (its tip) above the table
HEART_WIDTH_SHARE = 0.8     # its width, as a share of the distance between the two bases
HEART_POINTS = 32           # points along each half
HEART_TILT_DEG = 55.0       # fingers at most this far from pointing down while drawing
REACH_ERROR_MM = 3.0        # a planned point counts as reachable when the solution lands this close
VIEW_MARGIN_PX = 25
FPS = 20
VIDEO_SIZE = (1280, 720)
INSET_W = 400
TRAIL_BGR = {0: (147, 20, 255), 1: (60, 76, 231)}   # pink and red, for the two halves
TRAIL_RGBA = {0: (1.0, 0.08, 0.58, 1.0), 1: (0.91, 0.30, 0.24, 1.0)}


class Refused(Exception):
    """hello can't run here; nothing moved."""


# -- the heart ----------------------------------------------------------------------------------------

def heart_half(n=HEART_POINTS):
    """One half of a heart, evenly spaced along the curve, from the notch at the top to the point at the
    bottom. Units: the heart is 32 wide; x >= 0 (the right half), y up."""
    t = np.linspace(0, math.pi, 2000)
    curve = np.c_[16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    s = np.linspace(0, along[-1], n)
    return np.c_[np.interp(s, along, curve[:, 0]), np.interp(s, along, curve[:, 1])]


def _flat(v, down):
    v = np.asarray(v, float)
    return v - (v @ down) * down


def _unit(v):
    return v / np.linalg.norm(v)


def _forward(arm, down):
    """The way the arm faces across the table: from its base to its tool in the raised pose, pan centred."""
    q = {**arm.wave.RAISED, "shoulder_pan": 0.0, "wrist_roll": 0.0}
    points = real_arm.arm_points_board(arm.hand, [q[j] for j in real_arm.ARM])
    return _unit(_flat(points[-1] - points[0], down))


def order_across(arms):
    """The arms in order along the line between their bases, and that line's direction (None for one arm)."""
    arms = list(arms)
    if len(arms) < 2:
        return arms, None
    down = tower.down()
    a, b = arms
    across = _unit(_flat(b.frames.board_from_base[:3, 3] - a.frames.board_from_base[:3, 3], down))
    side = _flat(_forward(a, down) + _forward(b, down), down)
    if np.cross(across, side) @ down > 0:      # keep "across" running left to right as seen from behind the arms
        return [b, a], -across
    return [a, b], across


def _in_view(points):
    lens = stations.current().cameras["tower"].lens
    w, h = lens.image_size
    for px in tower.project(points):
        if px is None or not (VIEW_MARGIN_PX <= px[0] < w - VIEW_MARGIN_PX and VIEW_MARGIN_PX <= px[1] < h - VIEW_MARGIN_PX):
            return False
    return True


def _solve_path(arm, points, seed):
    """Joint goals along points, each solved from the one before (no jumps between arm shapes). None when a
    point is out of reach."""
    goals, q = [], dict(seed)
    for k, point in enumerate(points):
        try:
            solved, error_mm, _ = arm.solve(point, max_tilt_deg=HEART_TILT_DEG, seed_only=k > 0, seed=q)
        except real_arm.Unreachable:
            return None
        if error_mm > REACH_ERROR_MM:
            return None
        q = {**q, **solved}
        goals.append(dict(solved))
    return goals


def plan_heart(arms, across):
    """Where the heart goes and how each arm draws its half: dict(points={hand: [...]}, goals={hand: [...]},
    order, centre, width_mm). The first arm along `across` draws its half from the top down, then the other
    from the bottom back up. Of the distances in front of the arms where the overhead camera sees the whole
    heart, it tries the middle one first, then the others outward, and keeps the first both arms reach."""
    down = tower.down()
    a, b = arms
    bases = [arm.frames.board_from_base[:3, 3] for arm in arms]
    spacing = float(np.linalg.norm(_flat(bases[1] - bases[0], down)))
    forward = _unit(_flat(_forward(a, down) + _forward(b, down), down))
    forward = _unit(forward - (forward @ across) * across)
    scale = HEART_WIDTH_SHARE * spacing / 32
    middle = tower.above_table(tower.on_table((bases[0] + bases[1]) / 2), HEART_LOW_MM + 17 * scale)
    half = heart_half() * scale
    up = -down                                     # the heart stands upright, facing the front

    def halves(distance):
        centre = middle + forward * distance
        return (centre, [centre - across * x + up * y for x, y in half],        # top down
                [centre + across * x + up * y for x, y in half[::-1]])          # bottom up

    seen = [d for d in range(40, 460, 10) if _in_view(halves(d)[1] + halves(d)[2])]
    if not seen:
        raise Refused("The overhead camera can't see a spot in front of the arms for the heart. Nothing moved.")
    seeds = {arm.hand: {**arm.start, **arm.wave.RAISED} for arm in arms}
    for distance in sorted(seen, key=lambda d: abs(d - seen[len(seen) // 2])):
        centre, first, second = halves(distance)
        legs = ((a, first), (b, second))
        if not all(_solve_path(arm, pts[::8] + [pts[-1]], seeds[arm.hand]) for arm, pts in legs):
            continue                               # a quick look with a few points first
        goals = {arm.hand: _solve_path(arm, pts, seeds[arm.hand]) for arm, pts in legs}
        if all(g is not None for g in goals.values()):
            return dict(points={a.hand: first, b.hand: second}, goals=goals, centre=centre, order=[a.hand, b.hand],
                        width_mm=32 * scale)
    raise Refused("No spot in front of the arms where both reach the heart and the overhead camera sees it. "
                  "Nothing moved.")


# -- the dance ----------------------------------------------------------------------------------------

def _pan_sign(arm, across):
    """+1 or -1: the pan direction that swings this arm's hand along `across` (+1 without one)."""
    if across is None:
        return 1.0
    q = {**arm.wave.RAISED, "wrist_roll": 0.0}
    ends = [real_arm.arm_points_board(arm.hand, [{**q, "shoulder_pan": pan}.get(j, 0.0) for j in real_arm.ARM])[-1]
            for pan in (-10.0, 10.0)]
    return 1.0 if (ends[1] - ends[0]) @ across > 0 else -1.0


def dance(arms, across, moves=FULL):
    """The routine: a list of steps, each {hand: joint goals}. Around the raised pose; every arm makes the
    same moves, swinging the same way across the table. moves: the swings (FULL, or ALONE before the station
    is measured)."""
    signs = {arm.hand: _pan_sign(arm, across) for arm in arms}

    def pose(arm, pan=0.0, lift=0.0, flex=0.0, roll=0.0, jaw=0.0):
        raised = arm.wave.RAISED
        return {"shoulder_pan": arm.start["shoulder_pan"] + signs[arm.hand] * pan,
                "shoulder_lift": raised["shoulder_lift"] + lift, "elbow_flex": raised["elbow_flex"],
                "wrist_flex": raised["wrist_flex"] + flex, "wrist_roll": arm.start["wrist_roll"] + roll,
                "gripper": jaw}

    def each(**kw):
        return {arm.hand: pose(arm, **kw) for arm in arms}

    m = moves
    steps = [each()]
    steps += [each(pan=k * m["pan"], flex=-k * m["flex"]) for k in (1, -1, 1, 0)]     # look one way, then the other
    steps += [each(jaw=jaw) for jaw in (m["jaw"], 0.0, m["jaw"], 0.0)]                 # snap the jaws twice
    steps += [each(roll=k * m["roll"]) for k in (1, -1, 0)]                           # twist the wrist
    steps += [each(lift=m["bow_lift"], flex=m["bow_flex"]), each()]                   # bow
    return steps


# -- moving -------------------------------------------------------------------------------------------

def _go(arms, goals, speed_deg_s):
    """Every arm to its goals at once, then settle; raises Blocked when an arm stops short."""
    pairs = [(arms[hand], target) for hand, target in goals.items()]
    if len(pairs) == 1:
        arm, target = pairs[0]
        arm.check_clear(target)
    real_arm.move_together(pairs, step=speed_deg_s * real_arm.TICK_S)
    for arm, _ in pairs:
        arrived, off = arm.settle()
        if not arrived:
            arm.hold_here()
            raise real_arm.Blocked(f"The {arm.hand} arm stopped short: joints off by {off}.")


def draw(arms, plan, trails):
    """The relay: each arm in turn goes to the start of its half, draws it (appending its fingertip to
    trails[hand] as it goes) and lifts clear to the raised pose before the next one starts."""
    for hand in plan["order"]:
        arm, goals = arms[hand], plan["goals"][hand]
        _go(arms, {hand: goals[0]}, SPEED_DEG_S)
        trails[hand].append(arm.tip_board_mm(arm.read()))
        for goal in goals[1:]:
            arm.check_clear(goal)
            real_arm.move_together([(arm, goal)], step=DRAW_SPEED_DEG_S * real_arm.TICK_S)
            trails[hand].append(arm.tip_board_mm(arm.read()))
        arrived, off = arm.settle()
        trails[hand].append(arm.tip_board_mm(arm.read()))
        if not arrived:
            arm.hold_here()
            raise real_arm.Blocked(f"The {hand} arm stopped short while drawing: joints off by {off}.")
        _go(arms, {hand: {**arm.wave.RAISED, "shoulder_pan": arm.start["shoulder_pan"]}}, SPEED_DEG_S)


# -- pictures -----------------------------------------------------------------------------------------

def draw_trails(image, trails, order, plan=None):
    """The fingertip trails on a tower picture (the planned heart thin underneath, when given)."""
    out = image.copy()
    if plan is not None:
        for i, hand in enumerate(order):
            px = [p for p in tower.project(plan["points"][hand]) if p is not None]
            if len(px) > 1:
                cv2.polylines(out, [np.int32(px)], False, (235, 235, 235), 1, cv2.LINE_AA)
    for i, hand in enumerate(order):
        px = [p for p in tower.project(trails.get(hand, [])) if p is not None] if trails.get(hand) else []
        if len(px) > 1:
            cv2.polylines(out, [np.int32(px)], False, TRAIL_BGR[i % 2], 3, cv2.LINE_AA)
    return out


class Film:
    """The twin films itself: a front view with the trail drawn in the air, and the tower's picture inset.
    Installed as motion.real_arm.CLOCK, it grabs a frame every 1/FPS simulated seconds as the arms move."""

    def __init__(self, station, path, order, trails, plan=None):
        import mujoco as mj
        self.mj = mj
        self.twin, self.clock = station.twin, real_arm.CLOCK
        self.order, self.trails, self.plan = order, trails, plan
        w, h = VIDEO_SIZE
        self.renderer = mj.Renderer(self.twin.model, h, w)
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        self.camera = mj.MjvCamera()
        self.next = self.clock.monotonic()
        self.frames = 0
        self.inset = None

    def _world(self, board_mm):
        T = self.twin.world_from_board
        return T[:3, :3] @ (np.asarray(board_mm, float) / 1000) + T[:3, 3]

    def aim(self, look_at_board, forward_board):
        """Look at a board point from in front of the arms (forward_board: the way they face), a little to one
        side and above."""
        self.camera.lookat[:] = self._world(look_at_board)
        self.camera.distance = 0.8
        self.camera.elevation = -12
        f = self.twin.world_from_board[:3, :3] @ forward_board
        self.camera.azimuth = math.degrees(math.atan2(-f[1], -f[0])) + 12

    # the clock surface
    def monotonic(self):
        return self.clock.monotonic()

    def sleep(self, seconds):
        self.clock.sleep(seconds)
        while self.clock.monotonic() >= self.next:
            self.grab()
            self.next += 1.0 / FPS

    def __getattr__(self, name):
        return getattr(self.clock, name)

    def frame(self):
        """The current front view, trail included (RGB)."""
        mj = self.mj
        self.renderer.update_scene(self.twin.data, camera=self.camera)
        scene = self.renderer.scene
        for i, hand in enumerate(self.order):
            points = [self._world(p) for p in self.trails.get(hand, [])]
            for p0, p1 in zip(points, points[1:]):
                if scene.ngeom >= scene.maxgeom:
                    break
                g = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array(TRAIL_RGBA[i % 2], np.float32))
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.0035, p0, p1)
                g.emission = 0.6
                scene.ngeom += 1
        return self.renderer.render()

    def grab(self):
        front = cv2.cvtColor(self.frame(), cv2.COLOR_RGB2BGR)
        if self.inset is None or self.frames % 3 == 0:      # the inset is small: a new one every third frame
            top = draw_trails(self.twin.render("tower"), self.trails, self.order)
            self.inset = cv2.resize(top, (INSET_W, int(top.shape[0] * INSET_W / top.shape[1])), interpolation=cv2.INTER_AREA)
        inset, h = self.inset, self.inset.shape[0]
        y0, x0 = 16, front.shape[1] - INSET_W - 16
        front[y0 - 2:y0 + h + 2, x0 - 2:x0 + INSET_W + 2] = 255
        front[y0:y0 + h, x0:x0 + INSET_W] = inset
        cv2.putText(front, "overhead camera", (x0 + 8, y0 + h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                    1, cv2.LINE_AA)
        self.writer.write(front)
        self.frames += 1

    def close(self):
        self.writer.release()
        self.renderer.close()


# -- the command --------------------------------------------------------------------------------------

def twin_setup(args):
    """hello's own twin: an empty table, started fresh, kept apart from the task twin's saved state."""
    TWIN_STATE.mkdir(parents=True, exist_ok=True)
    scene = TWIN_STATE / "empty-table.json"
    scene.write_text(json.dumps(dict(note="An empty table, for ./so101 hello.", objects=[])))
    args.scene, args.twin_state, args.fresh = str(scene), str(TWIN_STATE), True


def dance_only(station, args):
    """True for the dance alone, one arm at a time: asked for, or a real station whose geometry isn't measured
    yet. Refuses when even the motors can't be driven (ports or ids not set), with the reasons."""
    if station.kind != "real":
        return bool(getattr(args, "dance_only", False))
    here = stations.current()
    if not here.problems(real=True):
        return bool(getattr(args, "dance_only", False))
    problems = here.motor_problems()
    if problems:
        raise Refused(" ".join(problems) + " Nothing moved.")
    station.backend.motors_only = True       # the ports and ids are settled; the geometry is not used
    return True


def _consent(station, args, hands, alone=False):
    if station.kind != "real" or args.yes:
        return
    if alone:
        message = (f"hello moves the real arms one at a time ({', '.join(hands)}): each switches on, rises, dances "
                   "with small swings and folds, while the other stays folded. The station isn't measured yet, so "
                   "this is the dance only. Clear about 40 cm around and above each arm, and keep the power switch "
                   "within reach.")
    else:
        what = ("dance, then draw a heart in the air together" if len(hands) == 2 else "dance")
        message = (f"hello moves the real arms ({', '.join(hands)}): they switch on, rise, {what} "
                   f"(at least {HEART_LOW_MM:.0f} mm above the table), and fold. Clear the table and the space around "
                   "the arms, and keep the power switch within reach.")
    if not sys.stdin.isatty():
        raise Refused(message + " A person should start it in a terminal, or pass --yes once they have agreed. "
                      "Nothing moved.")
    print(message)
    input("Press Enter to start, or Ctrl-C to stop. ")


def run(station, args):
    """`hello`: dance, and with two arms draw a heart; then fold. Prints what happened in plain words."""
    from harness import real_bench as bench

    hands = [args.hand] if args.hand else list(stations.current().hands)
    folder = station.folder("hello")
    try:
        alone = dance_only(station, args)
        _consent(station, args, hands, alone)
    except Refused as error:
        print(f"hello: {error}")
        return dict(ok=False, reason=str(error))
    if alone:
        return run_alone(station, args, hands, folder)
    arms, trails, film, cam = {}, {hand: [] for hand in hands}, None, None
    out = dict(ok=False, folder=str(folder))
    try:
        others_of = bench._keep_out(arms, station.backend)
        for hand in hands:
            arm = station.arm(hand, SPEED_DEG_S)
            arm.__enter__()
            arm.others = others_of(hand)
            arms[hand] = arm
        for hand, arm in arms.items():
            if arm.torque_on() and not arm.is_folded():
                raise Refused(f"The {hand} arm is up from an earlier run. Fold it first (./so101 fold), then say hello. "
                              "Nothing moved.")
        for arm in arms.values():
            arm.power_on(check=not args.no_check)
        order, across = order_across(arms.values())
        plan = plan_heart(order, across) if len(order) == 2 else None   # planned before anything moves
        names = [arm.hand for arm in order]
        index = bench._device(args, "tower")
        cam = station._camera("tower", index) if index is not None and index >= 0 else None
        before = cam.read() if cam is not None else None
        if station.twin is not None and not getattr(args, "no_video", False):
            film = Film(station, folder / "hello.mp4", names, trails, plan)
            down = tower.down()
            facing = _unit(sum(_forward(arm, down) for arm in order))
            bases = np.mean([arm.frames.board_from_base[:3, 3] for arm in order], axis=0)
            ahead = bases + facing * (90 if plan is None else 0.5 * float(np.linalg.norm(_flat(plan["centre"] - bases, down))))
            film.aim(tower.above_table(tower.on_table(ahead), 240), facing)
            real_arm.CLOCK = film
        _go(arms, {hand: {**arm.wave.RAISED} for hand, arm in arms.items()}, SPEED_DEG_S)
        print(f"hello ({station.kind}): {' and '.join(names)} {'arm' if len(names) == 1 else 'arms'} switched on and raised.")
        steps = dance(order, across)
        for goals in steps:
            _go(arms, goals, SPEED_DEG_S)
        print(f"  danced: {len(steps)} moves.")
        if plan is not None:
            draw(arms, plan, trails)
            misses = {hand: float(np.linalg.norm(np.asarray(trails[hand][-1]) - plan["points"][hand][-1])) for hand in names}
            first, second = (trails[hand] for hand in plan["order"])
            out["halves_meet_mm"] = dict(top=round(float(np.linalg.norm(np.subtract(first[0], second[-1]))), 1),
                                         bottom=round(float(np.linalg.norm(np.subtract(first[-1], second[0]))), 1))
            print(f"  drew a heart {plan['width_mm']:.0f} mm wide in the air, its tip {HEART_LOW_MM:.0f} mm above the table "
                  f"(each fingertip ended within {max(misses.values()):.0f} mm of its planned point).")
            if cam is not None:
                picture = draw_trails(cam.read(), trails, names, plan)
                cv2.imwrite(str(folder / "heart-overhead.jpg"), picture)
                out["overhead"] = str(folder / "heart-overhead.jpg")
            if film is not None:
                for _ in range(FPS):          # hold the finished heart for a second
                    film.grab()
                cv2.imwrite(str(folder / "heart.png"), cv2.cvtColor(film.frame(), cv2.COLOR_RGB2BGR))
                out["picture"] = str(folder / "heart.png")
            _go(arms, {hand: {**arm.wave.RAISED, "shoulder_pan": arm.start["shoulder_pan"]}
                       for hand, arm in arms.items()}, SPEED_DEG_S)
        for arm in arms.values():
            arm.fold()
        print("  folded, motors off.")
        if before is not None:
            cv2.imwrite(str(folder / "overhead-before.jpg"), before)
        out.update(ok=True, dance_moves=len(steps), heart=plan is not None)
    except Refused as error:
        print(f"hello: {error}")
        out["reason"] = str(error)
        for arm in arms.values():
            if arm.motors_on and not arm.continued:
                arm.stay = False         # switched on for this and still folded: off again
    except (real_arm.Blocked, real_arm.Unreachable) as error:
        print(f"hello stopped: {error} The motors hold the arms where they are. Fold them with ./so101 fold.")
        out["reason"] = str(error)
    except KeyboardInterrupt:
        print("\nStopped. The motors hold the arms where they are. Fold them with ./so101 fold.")
        for arm in arms.values():
            if arm.motors_on:
                arm.hold_here()
        out["reason"] = "stopped by the person"
    finally:
        if cam is not None:
            cam.close()
        if film is not None:
            real_arm.CLOCK = film.clock
            film.close()
            out["video"] = str(folder / "hello.mp4")
        for arm in arms.values():
            arm.__exit__(None, None, None)
    for key, label in (("video", "Video"), ("picture", "Picture"), ("overhead", "Overhead camera")):
        if key in out and out.get("ok"):
            print(f"  {label}: {Path(out[key]).relative_to(ROOT) if Path(out[key]).is_relative_to(ROOT) else out[key]}")
    (folder / "hello.json").write_text(json.dumps(bench.plain(out), indent=1))
    return out


def _fold_by_joints(arms, arm, speed):
    """Fold through joint moves only: the raised pose with the pan and roll it started at, then the folded pose it
    started from. The way up from folded is clear (raise_up), so the way back down is too. For a station whose
    geometry isn't measured, where fold's straight lift is planned in an unmeasured frame."""
    _go(arms, {arm.hand: {**arm.wave.RAISED, "shoulder_pan": arm.start["shoulder_pan"],
                          "wrist_roll": arm.start["wrist_roll"], "gripper": 0.0}}, speed)
    _go(arms, {arm.hand: {j: arm.start[j] for j in real_arm.ARM}}, speed)
    arm.bias = {j: 0.0 for j in real_arm.ARM}
    arm.stay = False                  # folded: the motors go off when the arm is let go


def run_alone(station, args, hands, folder):
    """The dance alone, one arm at a time, the others folded; joint moves only (ALONE's swings, slower)."""
    out = dict(ok=False, folder=str(folder), dance_only=True, heart=False)
    film = None
    unmeasured = station.kind == "real" and bool(stations.current().problems(real=True))
    where = f"{station.kind}, dance only" + (": the station isn't measured yet" if unmeasured else "")
    print(f"hello ({where}): one arm at a time.")
    try:
        for hand in hands:            # every arm folded before any moves
            arm = station.arm(hand, ALONE_SPEED_DEG_S)
            with arm:
                if arm.torque_on() and not arm.is_folded():
                    raise Refused(f"The {hand} arm is up from an earlier run. Fold it first (./so101 fold), then say "
                                  "hello. Nothing moved.")
        if station.twin is not None and not getattr(args, "no_video", False):
            film = Film(station, folder / "hello.mp4", hands, {})
            down = tower.down()
            sketches = [types.SimpleNamespace(hand=hand, wave=station.backend.wave) for hand in hands]
            bases = np.mean([real_arm.Frames(hand).board_from_base[:3, 3] for hand in hands], axis=0)
            facing = _unit(sum(_forward(arm, down) for arm in sketches))
            film.aim(tower.above_table(tower.on_table(bases + 90 * facing), 240), facing)
            film.camera.distance = 0.95            # one arm stands up tall: a wider shot
            real_arm.CLOCK = film
        moves = 0
        for hand in hands:
            arm = station.arm(hand, ALONE_SPEED_DEG_S)
            with arm:
                arm.others = None     # no keep-out from unmeasured geometry: the other arm is folded and still
                arms = {hand: arm}
                arm.power_on(check=not args.no_check)
                _go(arms, {hand: dict(arm.wave.RAISED)}, ALONE_SPEED_DEG_S)
                steps = dance([arm], None, ALONE)
                for goals in steps:
                    _go(arms, goals, ALONE_SPEED_DEG_S)
                _fold_by_joints(arms, arm, ALONE_SPEED_DEG_S)
                moves += len(steps)
            print(f"  {hand} arm: switched on, danced ({len(steps)} moves), folded, motors off.")
        out.update(ok=True, dance_moves=moves)
        if unmeasured:
            print("  Next: measure the station (docs/SETUP.md). Then hello dances with both arms together and "
                  "draws a heart.")
    except Refused as error:
        print(f"hello: {error}")
        out["reason"] = str(error)
    except (real_arm.Blocked, real_arm.Unreachable) as error:
        print(f"hello stopped: {error} The motors hold the arm where it is. Fold it with ./so101 fold.")
        out["reason"] = str(error)
    except KeyboardInterrupt:
        print("\nStopped. The motors hold the arm where it is. Fold it with ./so101 fold.")
        out["reason"] = "stopped by the person"
    finally:
        if film is not None:
            real_arm.CLOCK = film.clock
            film.close()
            out["video"] = str(folder / "hello.mp4")
    if out.get("ok") and "video" in out:
        print(f"  Video: {Path(out['video']).relative_to(ROOT) if Path(out['video']).is_relative_to(ROOT) else out['video']}")
    from harness import real_bench as bench
    (folder / "hello.json").write_text(json.dumps(bench.plain(out), indent=1))
    return out
