"""The stage ladder: how far an episode got, from a truth trace (see eval.truth).

Each stage is True, False, or None when the task does not require it. The
ladder score is the highest stage reached in an unbroken run of the task's
required stages, so a stage that is not required is skipped, and a failed
required stage ends the run even if later stages hold. 0 means stage 1 failed.

Stages:
 1 see and choose  - the policy's declared target, or else the first object a
                     fingertip midpoint came within APPROACH_MM of, is the task target
 2 approach        - a fingertip midpoint came within APPROACH_MM of the target's surface
 3 contact         - arm-target normal force over CONTACT_N for CONTACT_SAMPLES consecutive samples
 4 object moves    - the target moved MOVE_MM or turned MOVE_DEG from its start at some sample
 5 grasp and carry - both jaws of one hand on the target, its underside LIFT_MM above its
                     support and nothing but that hand touching it for HOLD_S, and carried
                     CARRY_MM (3-D, lifting included) from where that grasp began
 6 placed          - the task's loose goal holds at the end
 7 placed strict   - the strict goal holds at the end, and the target is stable, released,
                     tilted under STRICT_TILT_DEG, and every other object moved under OTHERS_MM
"""

import math

import numpy as np

from sim_assets.objects import TABLE_TOP_Z


STAGES = {1: "see and choose", 2: "approach", 3: "contact", 4: "object moves",
          5: "grasp and carry", 6: "placed", 7: "placed strict"}

APPROACH_MM = 25.
CONTACT_N = .05
CONTACT_SAMPLES = 3
MOVE_MM = 10.
MOVE_DEG = 5.
LIFT_MM = 15.
HOLD_S = .5
CARRY_MM = 30.
JAW_GAP_SAMPLES = 2          # brief jaw-contact flicker tolerated inside one grasp
STRICT_TILT_DEG = 10.
OTHERS_MM = 10.
STABLE_SPEED_M_S = .01
STABLE_SPIN_RAD_S = .1
RESTING_MM = 3.

PUSH_LOOSE_ALONG_MM = 25.
PUSH_LOOSE_ACROSS_MM = 25.
PUSH_STRICT_TOLERANCE_MM = 12.
TOUCH_STRICT_DRIFT_MM = 15.


# ---------------------------------------------------------------- helpers

def _rotation(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def turn_deg(q1, q2):
    """Angle between two orientations, in degrees."""
    dot = abs(float(np.dot(q1, q2)))/(np.linalg.norm(q1)*np.linalg.norm(q2))
    return math.degrees(2*math.acos(min(1., dot)))


def _moved_mm(a, b):
    return 1000*float(np.linalg.norm(np.subtract(a["pos"], b["pos"])))


def _runs(mask, max_gap=0):
    """(start, end) index pairs of True runs, bridging gaps of up to max_gap False samples."""
    runs, start, gap = [], None, 0
    for i, value in enumerate(mask):
        if value:
            if start is None:
                start = i
            gap, end = 0, i
        elif start is not None:
            gap += 1
            if gap > max_gap:
                runs.append((start, end))
                start, gap = None, 0
    if start is not None:
        runs.append((start, end))
    return runs


def corners_xy(obj):
    """The xy projection of a box's eight corners."""
    rot = _rotation(obj["quat"])
    half = np.array(obj["size"])/2
    signs = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])
    return (np.array(obj["pos"]) + (signs*half) @ rot.T)[:, :2]


def in_region(points_xy, region):
    """Which xy points lie inside a region (zone frame, inclusive)."""
    yaw = region.get("yaw_rad", 0.)
    c, s = math.cos(yaw), math.sin(yaw)
    delta = np.atleast_2d(points_xy) - np.array(region["center_m"])
    local = delta @ np.array([[c, -s], [s, c]])
    return np.all(np.abs(local) <= np.array(region["half_size_m"]) + 1e-9, axis=1)


def support_top(sample, object_id):
    """Height of the highest surface under an object's centre: the table or another object's top."""
    obj = sample["objects"][object_id]
    x, y = obj["pos"][:2]
    top = TABLE_TOP_Z
    for other_id, other in sample["objects"].items():
        if other_id == object_id:
            continue
        lo, hi = other["aabb_min"], other["aabb_max"]
        if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and hi[2] <= obj["lowest_z"] + .005:
            top = max(top, hi[2])
    return top


def contact_runs(trace, target):
    """Runs of samples where the arms press the target over CONTACT_N."""
    return _runs([sum(s["objects"][target]["force"].values()) > CONTACT_N for s in trace])


def touched(trace, target):
    return any(end - start + 1 >= CONTACT_SAMPLES for start, end in contact_runs(trace, target))


# ---------------------------------------------------------------- stages

def chosen_object(trace, declared_target=None):
    """The declared target, or else the first object a fingertip midpoint approached."""
    if declared_target is not None:
        return declared_target, "declared"
    for sample in trace:
        best = None
        for distances in sample["surface_mm"].values():
            for object_id, mm in distances.items():
                if mm <= APPROACH_MM and (best is None or mm < best[1]):
                    best = (object_id, mm)
        if best is not None:
            return best[0], "first approached"
    return None, "none"


def nearest_approach_mm(trace, target):
    return min(min(d[target] for d in s["surface_mm"].values()) for s in trace)


def largest_motion(trace, target):
    start = trace[0]["objects"][target]
    moved = max(_moved_mm(s["objects"][target], start) for s in trace)
    turned = max(turn_deg(s["objects"][target]["quat"], start["quat"]) for s in trace)
    return moved, turned


def best_carry(trace, target):
    """The best lifted hold over every one-hand two-jaw grasp: a passing one first, then the longest.

    carried_mm is the largest displacement of the target from where that grasp began."""
    best, best_key = dict(hand=None, held_s=0., carried_mm=0., lift_mm=0.), (False, 0., 0.)
    for hand in trace[0]["tips"]:
        gripped = [min(s["objects"][target]["jaw_force"][hand].values()) > CONTACT_N for s in trace]
        for start, end in _runs(gripped, JAW_GAP_SAMPLES):
            window = trace[start:end + 1]
            lifts = [1000*(s["objects"][target]["lowest_z"] - support_top(s, target)) for s in window]
            # Held, not propped: nothing but this hand touches the target.
            airborne = [set(s["objects"][target]["touching"]) <= {hand} for s in window]
            origin = window[0]["objects"][target]
            carried = max(_moved_mm(s["objects"][target], origin) for s in window)
            lifted = [lift >= LIFT_MM and free for lift, free in zip(lifts, airborne)]
            for a, b in _runs(lifted, JAW_GAP_SAMPLES):
                held = window[b]["t"] - window[a]["t"]
                key = (held >= HOLD_S and carried >= CARRY_MM, held, carried)
                if key > best_key:
                    best_key = key
                    best = dict(hand=hand, held_s=round(held, 3), carried_mm=round(carried, 1),
                                lift_mm=round(max(lifts[a:b + 1]), 1))
    return best


def goal_met(goal, trace, strict):
    """Whether the task goal holds at the end of the trace, with the measurements used."""
    target = goal["target"]
    first, last = trace[0]["objects"][target], trace[-1]["objects"][target]
    kind = goal["kind"]
    if kind == "touch":
        drift = _moved_mm(last, first)
        ok = touched(trace, target) and (not strict or drift < TOUCH_STRICT_DRIFT_MM)
        return ok, dict(drift_mm=round(drift, 1))
    if kind == "push":
        unit = np.array(goal["direction_xy"], float)
        unit /= np.linalg.norm(unit)
        delta = 1000*(np.array(last["pos"][:2]) - first["pos"][:2])
        along = float(delta @ unit)
        across = abs(float(delta[0]*unit[1] - delta[1]*unit[0]))
        if strict:
            ok = (abs(along - goal["distance_mm"]) <= PUSH_STRICT_TOLERANCE_MM
                  and across <= PUSH_STRICT_TOLERANCE_MM)
        else:
            ok = along >= PUSH_LOOSE_ALONG_MM and across <= PUSH_LOOSE_ACROSS_MM
        return ok, dict(along_mm=round(along, 1), across_mm=round(across, 1))
    if kind == "in_region":
        region = goal["region"]
        center_in = bool(in_region(last["pos"][:2], region)[0])
        if not strict:
            return center_in, dict(center_inside=center_in)
        corners_in = int(in_region(corners_xy(last), region).sum())
        resting = (1000*(last["lowest_z"] - TABLE_TOP_Z) <= RESTING_MM and "table" in last["touching"])
        return (corners_in == 8 and resting), dict(center_inside=center_in, corners_inside=corners_in,
                                                   on_table=bool(resting))
    raise ValueError(f"Unknown goal kind {kind!r}.")


def final_conditions(trace, target):
    """The strict end-state checks shared by every task."""
    first, last = trace[0]["objects"], trace[-1]["objects"]
    obj = last[target]
    others = {i: round(_moved_mm(last[i], first[i]), 1) for i in last if i != target}
    checks = dict(
        stable=obj["speed"] < STABLE_SPEED_M_S and obj["spin"] < STABLE_SPIN_RAD_S,
        released=not any(f > 0 for f in obj["force"].values()) and not set(obj["touching"]) & set(trace[-1]["tips"]),
        upright=obj["tilt_deg"] < STRICT_TILT_DEG,
        others_still=all(mm < OTHERS_MM for mm in others.values()),
    )
    return checks, dict(tilt_deg=round(obj["tilt_deg"], 1), others_moved_mm=others)


def score(trace, goal, required_stages, declared_target=None):
    """Stage values, the ladder score and the measurements behind them."""
    if not trace:
        raise ValueError("A trace needs at least one sample.")
    target = goal["target"]
    chosen, how = chosen_object(trace, declared_target)
    moved, turned = largest_motion(trace, target)
    carry = best_carry(trace, target)
    loose, loose_details = goal_met(goal, trace, strict=False)
    strict, strict_details = goal_met(goal, trace, strict=True)
    finals, final_details = final_conditions(trace, target)
    nearest = nearest_approach_mm(trace, target)
    runs = contact_runs(trace, target)
    values = {
        1: chosen == target,
        2: nearest <= APPROACH_MM,
        3: any(end - start + 1 >= CONTACT_SAMPLES for start, end in runs),
        4: moved >= MOVE_MM or turned >= MOVE_DEG,
        5: carry["held_s"] >= HOLD_S and carry["carried_mm"] >= CARRY_MM,
        6: bool(loose),
        7: bool(strict) and all(finals.values()),
    }
    required = set(required_stages)
    stages = {s: (bool(values[s]) if s in required else None) for s in STAGES}
    reached = 0
    for s in sorted(STAGES):
        if s not in required:
            continue
        if not stages[s]:
            break
        reached = s
    details = dict(
        chosen=chosen, chosen_by=how, nearest_approach_mm=round(nearest, 1),
        longest_contact_samples=max((end - start + 1 for start, end in runs), default=0),
        moved_mm=round(moved, 1), turned_deg=round(turned, 1), carry=carry,
        loose=loose_details, strict=strict_details, final={**{k: bool(v) for k, v in finals.items()}, **final_details},
        all_stage_values={s: bool(v) for s, v in values.items()},
    )
    return dict(stages=stages, score=reached, details=details)
