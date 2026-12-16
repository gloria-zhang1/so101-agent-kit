"""Hand skills: grasp, lift_test, place, push, brace, release, retreat.

Every skill takes `hand` and explicit object or region descriptions
(harness.contracts.ObjectState / Region), never a hard-coded object or side.
Each one states its preconditions, refuses before moving when they fail, and
checks its postcondition with perception and proprioception only.
"""

import math

import mujoco as mj
import numpy as np

from harness.contracts import check_hand, failure, reason_code, success, to_mm
from motion.arm_index import ArmIndex
from sim_assets.live_sim import READY
from motion.clearance import HandSweep, obstacles_from_objects
from motion.hand_surfaces import hand_surfaces
from motion.ik import angle_deg, opening_axis, point_xyz, solve_from
from motion.servo import STEP_S, move_to, pitched, radial, wait


APPROACH_PITCHES = (90., 70., 55.)   # degrees below horizontal; 90 is straight down
JAW_MARGIN_MM = 20.                  # open this much wider than the object before closing
# Beyond about 50 degrees of jaw opening the moving finger swings sideways and can no
# longer reach down around an object, so a grasp from above uses less than the full opening.
POINTING_JAW_LIMIT_DEG = 50.
CLEARANCE_MM = 50.                   # pre-grasp and retreat height above the target
CARRY_LIFT_MM = 40.                  # lift a held object at least this much before carrying it
STOW_PAN_DEG = 45.                   # stow turns the ready posture this far outward at the shoulder
STOW_LIFT_DEG = -15.                 # and tilts the upper arm back by this much, folding the hand up and back
PUSH_DESCEND_MM_S = 25.              # dropping beside the object into free space
PUSH_STROKE_MM_S = 15.               # the stroke itself, in contact
SURFACE_CLEAR_MM = 2.                # a pushing hand's lowest part stays this far above what the object stands on
PUSH_BITE_MM = 4.                    # and its contact point at least this far below the object's top
SWEEP_MARGIN_MM = 12.                # long moves keep the hand this far (plus perception uncertainty) from objects


def _m(mm):
    return np.asarray(mm, dtype=float) / 1000.


def _hand_drop_mm(ctx, hand, q, aim):
    """How far the hand's lowest part sits below its contact point `aim` in posture q (mm)."""
    sweep = HandSweep(ctx.sim.model, hand, ctx.sim.data)
    sweep.pose(np.asarray(q, dtype=float)[:5])
    return 1000 * (float(point_xyz(sweep.data, sweep.arm, aim)[2]) - sweep.lowest_z())


def surroundings(ctx, hand):
    """move_to arguments for a long move of `hand`: every perceived object no hand holds is an
    obstacle, and an object this hand holds travels with it."""
    snapshot = ctx.perception.snapshot()
    held_ids = {held["object_id"] for held in ctx.holding.values()}
    obstacles = obstacles_from_objects(snapshot["objects"], margin_mm=SWEEP_MARGIN_MM, exclude=held_ids)
    carried = None
    held = ctx.holding.get(hand)
    seen = None if held is None else next((o for o in snapshot["objects"] if o["id"] == held["object_id"]), None)
    if seen is not None:
        size = np.asarray(seen["size_mm"], dtype=float) / 1000
        offset = held["object_from_tips_m"] or [0., 0., -size[2] / 2]
        across = max(size[:2]) / 2
        carried = (offset, np.array([across, across, size[2] / 2]) + .005)
    return dict(obstacles=obstacles, carried=carried)


def _horizontal_axes(obj):
    yaw = math.radians(obj["yaw_deg"])
    return np.array([math.cos(yaw), math.sin(yaw), 0.]), np.array([-math.sin(yaw), math.cos(yaw), 0.])


def _extent_along(obj, axis):
    """Object width (mm) along a horizontal unit axis."""
    ex, ey = _horizontal_axes(obj)
    sx, sy, _ = obj["size_mm"]
    return abs(float(np.dot(axis, ex))) * sx + abs(float(np.dot(axis, ey))) * sy


def _misalignment_deg(obj, axis):
    """Angle (0-45 degrees) between a horizontal axis and the nearest side of the object."""
    ex, _ = _horizontal_axes(obj)
    angle = math.degrees(math.atan2(axis[1], axis[0]) - math.atan2(ex[1], ex[0])) % 90.
    return min(angle, 90. - angle)


def _turn_about_vertical(vector, radians):
    c, s_ = math.cos(radians), math.sin(radians)
    v = np.asarray(vector, dtype=float)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])


def _top_mm(obj):
    return obj["center_mm"][2] + obj["size_mm"][2] / 2


def _clear_point(ctx, hand, point, back, *, approach, opening=None, facing=None, aim="tips", tol_deg=5.):
    """The farthest of 50, 30 or 15 mm from `point` along unit `back` that the hand can reach
    with this approach. Close to the base, high poses can be out of reach, so the
    clearance shrinks instead of failing. Returns (position, IK plan) or (None, None)."""
    for mm in (CLEARANCE_MM, 30., 15.):
        candidate = point + np.asarray(back, dtype=float) * mm / 1000
        plan = solve_from(ctx.sim, hand, candidate, approach=approach, opening=opening, facing=facing, point=aim,
                          tol_mm=3., tol_deg=tol_deg)
        if plan["ok"]:
            return candidate, plan
    return None, None


def measure(ctx, object_id, samples=5):
    """Average several perception readings of one object, as a camera averages frames.

    Postconditions compare positions before and after a motion; single noisy readings
    can make a small motion look like a large one. Returns None if the object is not seen.
    """
    seen = [s for s in (ctx.perception.track(object_id) for _ in range(samples)) if s is not None]
    if not seen:
        return None
    out = dict(seen[-1])
    out["center_mm"] = [round(float(v), 1) for v in np.mean([s["center_mm"] for s in seen], axis=0)]
    angles = np.radians([s["yaw_deg"] for s in seen])
    out["yaw_deg"] = round(math.degrees(math.atan2(np.sin(angles).mean(), np.cos(angles).mean())), 1)
    out["uncertainty_mm"] = round(float(seen[-1]["uncertainty_mm"]) / math.sqrt(len(seen)), 2)
    return out


def set_gap(ctx, hand, gap_mm, *, tol_mm=3., timeout_s=3.):
    """Open or close the empty jaw to a fingertip gap. Returns the final gap (mm)."""
    deadline = ctx.sim.data.time + timeout_s
    while ctx.sim.data.time < deadline:
        error = gap_mm - ctx.gap_mm(hand)
        if abs(error) <= tol_mm:
            break
        step = STEP_S if abs(error) > 8 else .02
        ctx.mux.command({hand: ctx.mux.hold_action(hand, "open" if error > 0 else "close")}, step)
        ctx.sim.tick(step)
    ctx.mux.idle(STEP_S)
    return ctx.gap_mm(hand)


def _close_on(ctx, hand, width_mm, timeout_s=3.):
    """Close until both jaws touch and the gap stops shrinking. Returns (status, gap_mm)."""
    deadline = ctx.sim.data.time + timeout_s
    history = []
    while ctx.sim.data.time < deadline:
        ctx.mux.command({hand: ctx.mux.hold_action(hand, "close")}, STEP_S)
        ctx.sim.tick(STEP_S)
        gap = ctx.gap_mm(hand)
        history.append(gap)
        if gap < width_mm - 10:
            return "missed", gap
        if len(ctx.jaw_contacts(hand)) == 2 and len(history) >= 4 and history[-4] - gap < .3:
            return "closed", gap
    return "timeout", ctx.gap_mm(hand)


CLOSE_ACROSS = ("narrow_side", "wide_side")


def _grasp_candidates(ctx, hand, obj, max_gap_mm, close_across=None):
    """Feasible (width, pitch, approach, opening axis) choices, narrowest first.

    close_across picks which horizontal side of the object the jaw closes across:
    "narrow_side", "wide_side", or None for whichever fits and reaches.
    """
    if close_across not in (None, *CLOSE_ACROSS):
        raise ValueError(f"close_across is one of {CLOSE_ACROSS} or None.")
    center = _m(obj["center_mm"])
    out = []
    short, long_ = _horizontal_axes(obj)
    axes = (short, long_) if obj["size_mm"][0] <= obj["size_mm"][1] else (long_, short)
    narrow_mm, wide_mm = sorted(obj["size_mm"][:2])
    toward = radial(ctx.sim, hand, center)
    tangential = np.array([-toward[1], toward[0], 0.])
    for pitch in APPROACH_PITCHES:
        approach = pitched(toward, pitch)
        # Straight down can open along either object axis; tilted, the jaw opens across the arm's plane.
        openings = axes if pitch == 90. else (tangential,)
        for axis in openings:
            width = _extent_along(obj, axis)
            if width + JAW_MARGIN_MM > max_gap_mm:
                continue
            # A tilted grasp can only close along the arm's sideways direction; if that runs
            # diagonally across the object, the jaw closes on corners and slips. Skip it.
            if pitch != 90. and _misalignment_deg(obj, axis) > 20.:
                continue
            if close_across is not None:
                nearer = "narrow_side" if abs(width - narrow_mm) <= abs(width - wide_mm) else "wide_side"
                if nearer != close_across:
                    continue
            out.append((width, pitch, approach, axis))
    out.sort(key=lambda c: (c[0], -c[1]))
    return out


def grasp(ctx, hand, obj, close_across=None):
    """Close one hand around `obj` from above and confirm it lifts with the hand.

    close_across: "narrow_side", "wide_side", or None (the narrowest that fits and reaches).
    The wrist rolls so the jaw closes across that side.
    Preconditions: the hand holds nothing; the chosen width of the object fits inside
    the open jaw with a 20 mm margin; a grasp pose is reachable.
    Postcondition: lift_test passes (object rose with the hand, both jaws touch).
    """
    check_hand(hand)
    if hand in ctx.holding:
        return failure("precondition_failed", f"The {hand} hand is already holding {ctx.holding[hand]['object_id']}.")
    arm = ArmIndex(ctx.sim.model, hand)
    max_gap_mm = 1000 * arm.tip_gap_at(math.radians(POINTING_JAW_LIMIT_DEG))
    candidates = _grasp_candidates(ctx, hand, obj, max_gap_mm, close_across)
    if not candidates:
        narrowest = min(obj["size_mm"][:2]) if close_across != "wide_side" else max(obj["size_mm"][:2])
        return failure("jaw_range", f"The object is at least {narrowest:.0f} mm across that side; past "
                                    f"{max_gap_mm:.0f} mm of opening the fingers swing sideways and cannot reach "
                                    f"around it, and the grasp needs a {JAW_MARGIN_MM:.0f} mm margin.",
                       max_gap_mm=round(max_gap_mm, 1))
    table_z = ctx.sim.scene_metadata["table_z_m"] * 1000
    depth = min(15., obj["size_mm"][2] / 2)
    grasp_z = max(_top_mm(obj) - depth, table_z + 4.)
    target = _m([obj["center_mm"][0], obj["center_mm"][1], grasp_z])
    chosen = None
    for width, pitch, approach, axis in candidates:
        plan = solve_from(ctx.sim, hand, target, approach=approach, opening=axis, point="tips", tol_mm=3., tol_deg=5.)
        if not plan["ok"]:
            continue
        above, above_plan = _clear_point(ctx, hand, target, -approach, approach=approach, opening=axis)
        if above is not None:
            chosen = (width, pitch, approach, axis, above, plan, above_plan)
            break
    if chosen is None:
        return failure("unreachable", "No straight-down or tilted grasp pose for this object is reachable by the "
                                      f"{hand} hand.", center_mm=obj["center_mm"])
    width, pitch, approach, axis, above, plan, above_plan = chosen
    set_gap(ctx, hand, width + JAW_MARGIN_MM)
    first = move_to(ctx.sim, hand, above, approach=approach, opening=axis, point="tips", mux=ctx.mux,
                    stop_check=ctx.stop_check, ik=above_plan, **surroundings(ctx, hand))
    if not first["ok"]:
        return first
    down = move_to(ctx.sim, hand, target, approach=approach, opening=axis, point="tips", mux=ctx.mux,
                   speed_mm_s=15., stop_check=ctx.stop_check, ik=plan, path="line")
    if not down["ok"]:
        retreat(ctx, hand)
        return down
    status, gap = _close_on(ctx, hand, width)
    if status != "closed":
        set_gap(ctx, hand, width + JAW_MARGIN_MM)
        retreat(ctx, hand)
        if status == "missed":
            return failure("missed", f"The jaw closed to {gap:.1f} mm without holding the {width:.0f} mm wide "
                                     "object; it may have moved or been mislocated.", gap_mm=round(gap, 1))
        return failure("no_contact", "Both jaws never settled against the object.", gap_mm=round(gap, 1))
    ctx.mux.squeeze(hand)
    seen = measure(ctx, obj["id"])
    tips = ArmIndex(ctx.sim.model, hand).tip_mid(ctx.sim.data)
    offset = None if seen is None else (_m(seen["center_mm"]) - tips).tolist()
    ctx.holding[hand] = dict(object_id=obj["id"], width_mm=width, approach=approach.tolist(),
                             opening=axis.tolist(), object_from_tips_m=offset,
                             height_mm=obj["size_mm"][2], yaw_deg=None if seen is None else seen["yaw_deg"])
    lifted = lift_test(ctx, hand)
    if not lifted["ok"]:
        set_gap(ctx, hand, width + JAW_MARGIN_MM)
        ctx.holding.pop(hand, None)
        ctx.mux.hold(hand)
        retreat(ctx, hand)
        return lifted
    return success(approach_pitch_deg=pitch, width_mm=round(width, 1), closed_gap_mm=round(gap, 1),
                   **lifted["measurements"])


def lift_test(ctx, hand, mm=20.):
    """Raise the holding hand and confirm the object rose with it.

    Postcondition: both jaws still touch, the gap did not collapse, the object rose
    at least 70% of the lift and stayed within 8 mm of where it sat in the hand.
    """
    check_hand(hand)
    held = ctx.holding.get(hand)
    if held is None:
        return failure("precondition_failed", f"The {hand} hand is not holding anything.")
    before = measure(ctx, held["object_id"])
    if before is None:
        return failure("unknown_object", "Perception lost the held object before the lift.")
    arm = ArmIndex(ctx.sim.model, hand)
    start = arm.site_xyz(ctx.sim.data)
    moved = move_to(ctx.sim, hand, start + np.array([0., 0., mm / 1000]), grip="close", mux=ctx.mux, path="line",
                    stop_check=ctx.stop_check)
    wait(ctx.sim, .3, ctx.mux)
    after = measure(ctx, held["object_id"])
    contacts = ctx.jaw_contacts(hand)
    gap = ctx.gap_mm(hand)
    if after is None:
        return failure("unknown_object", "Perception lost the object during the lift.")
    rise = after["center_mm"][2] - before["center_mm"][2]
    tips = arm.tip_mid(ctx.sim.data)
    drift = None
    if held["object_from_tips_m"] is not None:
        drift = 1000 * float(np.linalg.norm(_m(after["center_mm"]) - tips - np.asarray(held["object_from_tips_m"])))
    noise = 2.5 * after["uncertainty_mm"]
    measurements = dict(rise_mm=round(rise, 1), requested_mm=mm, gap_mm=round(gap, 1), jaw_contact=contacts,
                        drift_mm=None if drift is None else round(drift, 1), hand_moved=moved["ok"])
    if len(contacts) < 2 or gap < held["width_mm"] - 8:
        return failure("slipped", "The object is no longer held between both jaws.", **measurements)
    if rise < .7 * mm - noise:
        return failure("not_lifted", f"The object rose {rise:.1f} mm for a {mm:.0f} mm lift.", **measurements)
    if drift is not None and drift > 8 + noise:
        return failure("slipped", f"The object shifted {drift:.1f} mm inside the hand.", **measurements)
    return success(**measurements)


def _inside(obj_center_mm, region):
    yaw = math.radians(region["yaw_deg"])
    dx = obj_center_mm[0] - region["center_mm"][0]
    dy = obj_center_mm[1] - region["center_mm"][1]
    lx = math.cos(yaw) * dx + math.sin(yaw) * dy
    ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
    return abs(lx) <= region["half_size_mm"][0] and abs(ly) <= region["half_size_mm"][1]


def _wrap(angle, period=360.):
    return (angle + period / 2) % period - period / 2


def place(ctx, hand, region, turn_deg=None):
    """Lower the held object onto the table inside `region`, open, and withdraw.

    turn_deg: turn the held object this many degrees about the vertical on the way
    (wrist roll), or None to let the wrist turn freely.
    Preconditions: the hand holds an object; a lowering pose over the region is reachable;
    a turn needs an object grasped from straight above.
    Postcondition: perception sees the object resting on the table with its centre in
    the region, and neither jaw touches anything; a requested turn landed within 15 degrees.
    """
    check_hand(hand)
    held = ctx.holding.get(hand)
    if held is None:
        return failure("precondition_failed", f"The {hand} hand is not holding anything.")
    approach = np.asarray(held["approach"])
    opening = None   # without a requested turn, the object's heading is not part of the goal
    if turn_deg is not None:
        if not -180 <= turn_deg <= 180:
            return failure("precondition_failed", "Turns are between -180 and 180 degrees.")
        if angle_deg(approach, [0., 0., -1.]) > 10:
            return failure("precondition_failed", "Only an object grasped from straight above can be turned in "
                                                  "place; this one was grasped at a tilt.")
        # Turn in the air with a pure wrist roll. A box looks the same turned by 180
        # degrees, so if the roll range blocks this turn, try the equivalent one.
        turned = None
        for option in sorted({turn_deg, turn_deg - 180., turn_deg + 180.}, key=abs):
            if -150 <= option <= 150:
                turned = turn_wrist(ctx, hand, option)
                if turned["ok"] or reason_code(turned) != "precondition_failed":
                    break
        if turned is None or not turned["ok"]:
            return turned or failure("precondition_failed", "No turn within the wrist's range gives that heading.")
        # Keep the jaw where the turn left it for the rest of the place.
        opening = opening_axis(ctx.sim.data, ArmIndex(ctx.sim.model, hand))
        c, s_ = math.cos(math.radians(turned["measurements"]["turned_deg"])), math.sin(
            math.radians(turned["measurements"]["turned_deg"]))
    offset = np.asarray(held["object_from_tips_m"] or [0., 0., 0.])
    if turn_deg is not None:
        # The object's offset from the fingertips turned with the wrist.
        offset = np.array([c * offset[0] - s_ * offset[1], s_ * offset[0] + c * offset[1], offset[2]])
    table_z = ctx.sim.scene_metadata["table_z_m"]
    resting = np.array([*_m(region["center_mm"][:2]), table_z + held["height_mm"] / 2000 + .003])
    # Ways to hold the object over the region: the grip as it is, and (for a tilted grip)
    # the same grip turned about the vertical to point along the arm's direction there.
    # Turning about the vertical keeps the object flat; it only changes its heading.
    options = [(approach, offset)]
    if turn_deg is None and angle_deg(approach, [0., 0., -1.]) > 10:
        old = math.atan2(approach[1], approach[0])
        new_dir = radial(ctx.sim, hand, resting)
        angle = math.atan2(new_dir[1], new_dir[0]) - old
        options.append((_turn_about_vertical(approach, angle), _turn_about_vertical(offset, angle)))
    chosen = None
    for candidate_approach, candidate_offset in options:
        tips_goal = resting - candidate_offset
        above, above_plan = _clear_point(ctx, hand, tips_goal, [0., 0., 1.], approach=candidate_approach,
                                         opening=opening)
        if above is not None:
            chosen = candidate_approach, tips_goal, above, above_plan
            break
    if chosen is None:
        return failure("unreachable", f"The {hand} hand cannot lower an object into {region['label']} "
                                      "with its current grip.", region_mm=region["center_mm"])
    approach, tips_goal, above, above_plan = chosen
    # Lift to carrying height where the hand is before crossing the table, so the object
    # does not drag over the table or into other objects on the way. Far from the base the
    # hover point over the region can be low, so carry at least CARRY_LIFT_MM up from here.
    tips_now = ArmIndex(ctx.sim.model, hand).tip_mid(ctx.sim.data)
    for lift_mm in (CARRY_LIFT_MM, 25.):
        carry = [tips_now[0], tips_now[1], max(above[2], tips_now[2] + lift_mm / 1000)]
        if move_to(ctx.sim, hand, carry, point="tips", grip="close", mux=ctx.mux, stop_check=ctx.stop_check,
                   path="line", tol_mm=5.)["ok"]:
            break
    over = move_to(ctx.sim, hand, above, approach=approach, opening=opening, point="tips", grip="close",
                   mux=ctx.mux, stop_check=ctx.stop_check, ik=above_plan, **surroundings(ctx, hand))
    if not over["ok"]:
        return over
    down = move_to(ctx.sim, hand, tips_goal, approach=approach, opening=opening, point="tips", grip="close",
                   mux=ctx.mux, speed_mm_s=12., stop_check=ctx.stop_check, stall_s=.4, path="line")
    if not down["ok"] and not down["reason"].startswith("blocked"):
        return down
    released = release(ctx, hand)
    seen = measure(ctx, held["object_id"])
    if seen is None:
        return failure("unknown_object", "Perception lost the object after release.")
    measurements = dict(object_center_mm=seen["center_mm"], resting_on=seen["resting_on"],
                        tilt_deg=seen["tilt_deg"], jaw_contact=released["measurements"]["jaw_contact"])
    if not released["ok"]:
        return failure("not_released", "The object still touches the hand after opening.", **measurements)
    if seen["resting_on"] != "table":
        return failure("missed", "The object is not resting on the table.", **measurements)
    if seen["tilt_deg"] > 10:
        return failure("missed", f"The object came to rest tilted {seen['tilt_deg']:.0f} degrees, not flat.",
                       **measurements)
    if not _inside(seen["center_mm"], region):
        return failure("missed", f"The object came to rest outside {region['label']}.", **measurements)
    if turn_deg is not None and held.get("yaw_deg") is not None:
        # A box looks the same turned by 180 degrees, so compare headings modulo 180.
        turned = _wrap(seen["yaw_deg"] - held["yaw_deg"], 180.)
        measurements["turned_deg"] = round(turned, 1)
        if abs(_wrap(turned - turn_deg, 180.)) > 15:
            return failure("missed", f"The object turned {turned:.0f} degrees instead of {turn_deg:.0f}.",
                           **measurements)
    return success(**measurements)


def release(ctx, hand, extra_mm=20.):
    """Open the jaw wider than the held width, withdraw upward, and forget the held object."""
    check_hand(hand)
    held = ctx.holding.pop(hand, None)
    width = held["width_mm"] if held else ctx.gap_mm(hand)
    ctx.mux.hold(hand)
    set_gap(ctx, hand, width + extra_mm)
    back = retreat(ctx, hand)
    contacts = ctx.jaw_contacts(hand)
    if contacts:
        return failure("not_released", f"The {' and '.join(contacts)} jaw still touches something.",
                       jaw_contact=contacts, retreated=back["ok"])
    return success(jaw_contact=[], retreated=back["ok"])


def retreat(ctx, hand, mm=CLEARANCE_MM):
    """Raise the hand straight up by `mm`, keeping the jaw as it is."""
    check_hand(hand)
    arm = ArmIndex(ctx.sim.model, hand)
    goal = arm.site_xyz(ctx.sim.data) + np.array([0., 0., mm / 1000])
    grip = "close" if hand in ctx.holding else "hold"
    return move_to(ctx.sim, hand, goal, grip=grip, mux=ctx.mux, stop_check=ctx.stop_check, tol_mm=5., path="line")


SURFACES = ("fingertips", "flat_face")


def push(ctx, hand, obj, direction_deg, mm, surface="fingertips"):
    """Slide `obj` along the table by `mm` in the horizontal direction `direction_deg` (0 = +X, 90 = +Y).

    surface: "fingertips" (the closed finger ends, low on the object) or "flat_face"
    (the flat back of the fixed jaw, turned by the wrist to face the push direction:
    a wider, steadier paddle that does not ride over thin edges).
    Preconditions: the hand holds nothing; 5 <= mm <= 120; the start and end poses are
    reachable; the object is tall enough for the chosen surface to touch its side while the
    hand clears what it stands on (the flat face sits about 20 mm above the fingertips when
    pointing down, so it needs roughly 28 mm; thinner objects need the fingertips).
    Postcondition: the object moved at least 70% of `mm` along the direction and at most
    30% of `mm` sideways.
    """
    check_hand(hand)
    if surface not in SURFACES:
        raise ValueError(f"surface is one of {SURFACES}.")
    if hand in ctx.holding:
        return failure("precondition_failed", f"The {hand} hand is holding something; release it first.")
    if not 5 <= mm <= 120:
        return failure("precondition_failed", "Pushes cover 5 to 120 mm.")
    direction = np.array([math.cos(math.radians(direction_deg)), math.sin(math.radians(direction_deg)), 0.])
    before = measure(ctx, obj["id"]) or obj
    # Heights are measured from what the object stands on (the table, or a stack below it).
    support_z = before["center_mm"][2] - before["size_mm"][2] / 2
    tall = before["size_mm"][2]
    if surface == "flat_face":
        aim = hand_surfaces(ctx.sim.model, hand)["fixed_jaw_back_low"]
        gap = 12.
        height = max(15., min(20., .5 * tall))
        # Straight down first; the wrist's roll range stops just short of facing the jaw's back
        # directly away from the robot, and pointing straight down comes closest.
        options = [(np.array([0., 0., -1.]), direction), (None, direction)]
    else:
        aim = "tips"
        gap = 25.
        # Push low on the object so the fingertips cannot ride over a thin edge.
        height = max(5., min(9., .35 * tall))
        options = None
    reach_back = _extent_along(before, direction) / 2 + gap
    behind = np.asarray(before["center_mm"][:2]) - direction[:2] * reach_back

    def ends(height_mm):
        start = _m([*behind, support_z + height_mm])
        return start, start + direction * (mm + gap) / 1000
    if options is None:
        options = [(pitched(radial(ctx.sim, hand, ends(height)[0]), pitch), None) for pitch in APPROACH_PITCHES]
    chosen, drop = None, None
    for approach, facing in options:
        # The hand reaches below its contact point (about 20 mm below the flat face when it
        # points down). Raise the contact until the hand clears what the object stands on;
        # if that puts it above the object's side, this surface cannot push this object.
        h, a = height, None
        for _ in range(3):
            start, finish = ends(h)
            a = solve_from(ctx.sim, hand, start, approach=approach, facing=facing, point=aim, tol_mm=3., tol_deg=6.)
            if not a["ok"]:
                break
            drop = _hand_drop_mm(ctx, hand, a["q"], aim)
            if drop + SURFACE_CLEAR_MM <= h + .5:
                break
            h = drop + SURFACE_CLEAR_MM
            if h > tall - PUSH_BITE_MM:
                a = None
                break
        if a is None or not a["ok"]:
            continue
        b = solve_from(ctx.sim, hand, finish, approach=approach, facing=facing, point=aim, tol_mm=3., tol_deg=6.)
        if not b["ok"]:
            continue
        above, above_plan = _clear_point(ctx, hand, start, [0., 0., 1.], approach=approach, facing=facing,
                                         aim=aim, tol_deg=6.)
        if above is not None:
            chosen = (approach, facing)
            break
    if chosen is None:
        if drop is not None and drop + SURFACE_CLEAR_MM > tall - PUSH_BITE_MM:
            other = " Use the fingertips." if surface == "flat_face" else ""
            return failure("precondition_failed", f"With the {surface} the hand reaches {drop:.0f} mm below its "
                                                  f"contact point, so pushing this {tall:.0f} mm tall object would "
                                                  f"drag the hand over what it stands on.{other}",
                           hand_below_contact_mm=round(drop, 1), object_height_mm=round(tall, 1))
        return failure("unreachable", f"The {hand} hand cannot reach both ends of this push with its {surface}.",
                       start_mm=to_mm(ends(height)[0]), finish_mm=to_mm(ends(height)[1]))
    approach, facing = chosen
    set_gap(ctx, hand, 5.)
    for goal, speed, plan, path in ((above, 25., above_plan, "auto"), (start, PUSH_DESCEND_MM_S, a, "line")):
        moved = move_to(ctx.sim, hand, goal, approach=approach, facing=facing, point=aim, mux=ctx.mux,
                        speed_mm_s=speed, stop_check=ctx.stop_check, tol_deg=6., ik=plan, path=path,
                        **(surroundings(ctx, hand) if path == "auto" else {}))
        if not moved["ok"]:
            retreat(ctx, hand)
            return moved
    # The stroke in 20 mm legs, stopping at the first stall. (One continuous stroke was
    # tried: no faster over 30 scenes, and no more successful.)
    travelled, total = 0., mm + gap
    while travelled < total - 1e-6:
        leg = min(20., total - travelled)
        goal = start + direction * (travelled + leg) / 1000
        moved = move_to(ctx.sim, hand, goal, approach=approach, facing=facing, point=aim, mux=ctx.mux,
                        speed_mm_s=PUSH_STROKE_MM_S, path="line", stop_check=ctx.stop_check, tol_deg=8., tol_mm=4.)
        travelled += leg
        if not moved["ok"]:
            break
    retreat(ctx, hand)
    after = measure(ctx, obj["id"])
    if after is None:
        return failure("unknown_object", "Perception lost the object after the push.")
    delta = np.asarray(after["center_mm"][:2]) - np.asarray(before["center_mm"][:2])
    along = float(np.dot(delta, direction[:2]))
    sideways = abs(float(direction[0] * delta[1] - direction[1] * delta[0]))
    measurements = dict(moved_along_mm=round(along, 1), moved_sideways_mm=round(sideways, 1), requested_mm=mm,
                        surface=surface)
    noise = 2.5 * after["uncertainty_mm"]
    if along < .7 * mm - noise:
        code = "object_not_moved" if along < .2 * mm else "blocked"
        return failure(code, f"The object moved {along:.1f} mm of the requested {mm:.0f} mm.", **measurements)
    if sideways > .3 * mm + noise:
        return failure("slipped", f"The object drifted {sideways:.1f} mm sideways.", **measurements)
    return success(**measurements)


def brace(ctx, hand, xyz_mm, press_mm_s=2., surface="fingertips"):
    """Bring the closed hand down onto a surface at xyz_mm and keep pressing gently.

    surface: "fingertips" (finger ends pointing down) or "flat_face" (the flat back
    of the fixed jaw laid on the surface like a palm: a 57 x 20 mm pad that steadies
    a stack or holds a book down while the other hand works).
    Postcondition: the hand stalled against something within 15 mm of the target
    height (proprioception), and keeps pressing while other skills run.
    """
    check_hand(hand)
    if surface not in SURFACES:
        raise ValueError(f"surface is one of {SURFACES}.")
    if hand in ctx.holding:
        return failure("precondition_failed", f"The {hand} hand is holding something; release it first.")
    target = _m(xyz_mm)
    toward = radial(ctx.sim, hand, target)
    if surface == "flat_face":
        # The fixed jaw thickens near the wrist and sticks out past its flat back, so a level
        # palm lands on that base first. Tilt the hand so the finger end of the back lands first.
        tilt = math.radians(25.)
        aim = hand_surfaces(ctx.sim.model, hand)["fixed_jaw_back_low"]
        options = [(None, -math.sin(tilt) * toward + np.array([0., 0., -math.cos(tilt)]))]
    else:
        # Straight down first; far out, tilt the fingers outward as a grasp does.
        aim = "tips"
        options = [(pitched(toward, pitch), None) for pitch in APPROACH_PITCHES]
    set_gap(ctx, hand, 5.)
    above = None
    for approach, facing in options:
        above, above_plan = _clear_point(ctx, hand, target, [0., 0., 1.], approach=approach, facing=facing,
                                         aim=aim, tol_deg=8.)
        if above is not None:
            break
    if above is None:
        return failure("unreachable", f"The {hand} hand cannot bring its {surface} over that point.",
                       target_mm=list(xyz_mm))
    first = move_to(ctx.sim, hand, above, approach=approach, facing=facing, point=aim, mux=ctx.mux,
                    stop_check=ctx.stop_check, tol_deg=8., ik=above_plan, **surroundings(ctx, hand))
    if not first["ok"]:
        return first
    down = move_to(ctx.sim, hand, target - np.array([0., 0., .015]), approach=approach, facing=facing, point=aim,
                   path="line", mux=ctx.mux, speed_mm_s=10., stop_check=ctx.stop_check, stall_s=.4, tol_deg=8.)
    if down["ok"]:
        return failure("no_contact", "The hand reached 15 mm below the brace point without meeting a surface.")
    if not down["reason"].startswith("blocked"):
        return down
    from motion.ik import point_xyz
    contact_z = 1000 * point_xyz(ctx.sim.data, ArmIndex(ctx.sim.model, hand), aim)[2]
    if abs(contact_z - xyz_mm[2]) > 15:
        retreat(ctx, hand)
        return failure("blocked", f"The hand stopped {contact_z - xyz_mm[2]:.0f} mm from the brace height.")
    ctx.mux.press(hand, [0., 0., -1.], press_mm_s)
    return success(contact_height_mm=round(contact_z, 1), surface=surface)


def turn_wrist(ctx, hand, degrees, timeout_s=None):
    """Roll the wrist by `degrees` in place, e.g. to turn a held object or aim the wrist camera.

    The wrist camera turns with the hand, so its image rotates too.
    Preconditions: the turn stays inside the wrist's range.
    Postcondition: the measured wrist roll changed by `degrees` within 3 degrees.
    """
    check_hand(hand)
    if not -150 <= degrees <= 150:
        return failure("precondition_failed", "One wrist turn is at most 150 degrees each way.")
    arm = ArmIndex(ctx.sim.model, hand)
    start = float(arm.joint_q(ctx.sim.data)[4])
    goal = start + math.radians(degrees)
    low, high = arm.limits[4]
    if not low <= goal <= high:
        return failure("precondition_failed", f"That turn would leave the wrist's range of "
                                              f"{math.degrees(low):.0f} to {math.degrees(high):.0f} degrees.",
                       roll_deg=round(math.degrees(start), 1))
    grip = "close" if hand in ctx.holding else "hold"
    deadline = ctx.sim.data.time + (timeout_s or 2. + abs(degrees) / 8.)
    while ctx.sim.data.time < deadline:
        error = math.degrees(goal - arm.joint_q(ctx.sim.data)[4])
        if abs(error) <= 1.5:
            break
        if ctx.stop_check is not None and ctx.stop_check():
            break
        action = ctx.mux.hold_action(hand, grip)
        action["wrist_roll_deg_s"] = float(np.clip(3. * error, -10., 10.))
        ctx.mux.command({hand: action}, STEP_S)
        ctx.sim.tick(STEP_S)
    ctx.mux.settle(hand)
    ctx.mux.idle(STEP_S)
    turned = math.degrees(float(arm.joint_q(ctx.sim.data)[4]) - start)
    if abs(turned - degrees) > 3:
        return failure("blocked", f"The wrist turned {turned:.0f} of {degrees:.0f} degrees.", turned_deg=round(turned, 1))
    return success(turned_deg=round(turned, 1), roll_deg=round(math.degrees(start) + turned, 1))


def stow(ctx, hand):
    """Fold the hand back into the station's ready posture, turned outward at the shoulder, out
    of the shared middle of the table.

    Use it before the other hand works near the centre: the two wrists can collide there.
    It moves the joints toward a posture rather than the hand to a point: reaching a point
    near the base swung the wrist through a long arc and took about 13 s; turning the
    shoulder from the ready posture takes a few seconds. Wrist roll and jaw stay as they are.
    """
    check_hand(hand)
    arm = ArmIndex(ctx.sim.model, hand)
    base = ctx.sim.data.xpos[arm.root_body]
    outward = 1. if base[0] >= 0 else -1.
    now = arm.joint_q(ctx.sim.data)
    scratch = mj.MjData(ctx.sim.model)
    best = None
    for sign in (1., -1.):
        q = np.array(READY, dtype=float)
        q[0] += sign * math.radians(STOW_PAN_DEG)
        q[1] += math.radians(STOW_LIFT_DEG)
        q[4:] = now[4:]
        scratch.qpos[arm.qpos] = q
        mj.mj_kinematics(ctx.sim.model, scratch)
        site = arm.site_xyz(scratch)
        if best is None or outward * site[0] > outward * best[1][0]:
            best = q, site
    q, goal = best
    grip = "close" if hand in ctx.holding else "hold"
    return move_to(ctx.sim, hand, goal, ik=dict(ok=True, q=q.tolist()), grip=grip, mux=ctx.mux,
                   stop_check=ctx.stop_check, tol_mm=8., **surroundings(ctx, hand))