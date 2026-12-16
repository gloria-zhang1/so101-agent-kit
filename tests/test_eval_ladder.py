"""The stage ladder on synthetic truth traces, plus the runner's pure helpers."""

import math

import numpy as np
import pytest

from eval import ladder
from eval.runner import parse_seeds, summarize, wilson
from eval.tasks import TASKS
from eval.truth import surface_distance
from sim_assets.objects import TABLE_TOP_Z


BLOCK = (.04, .04, .04)
HANDS = ("left", "right")
DT = .02


def yaw_quat(yaw):
    return [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]


def obj(pos, size=BLOCK, yaw=0., force=0., jaws=(0., 0.), hand="right", touching=("table",), speed=0., spin=0.):
    pos = np.asarray(pos, float)
    quat = yaw_quat(yaw)
    rot = ladder._rotation(quat)
    extent = np.abs(rot) @ (np.asarray(size)/2)
    force_by_hand = {h: 0. for h in HANDS}
    jaw_force = {h: {"fixed": 0., "moving": 0.} for h in HANDS}
    force_by_hand[hand] = float(force)
    jaw_force[hand] = {"fixed": float(jaws[0]), "moving": float(jaws[1])}
    return {"pos": pos.tolist(), "quat": quat, "size": list(size), "aabb_min": (pos - extent).tolist(),
            "aabb_max": (pos + extent).tolist(), "lowest_z": float(pos[2] - extent[2]),
            "tilt_deg": 0., "speed": speed, "spin": spin, "force": force_by_hand, "jaw_force": jaw_force,
            "touching": sorted(touching)}


def sample(t, objects, tip, far=(0., .10, .20)):
    """A truth sample with the right fingertip at `tip` and the left one parked at `far`."""
    tips = {"left": list(far), "right": list(tip)}
    surface = {h: {i: 1000*surface_distance(tips[h], np.array(o["pos"]), ladder._rotation(o["quat"]),
                                            np.array(o["size"])/2)
                   for i, o in objects.items()} for h in HANDS}
    return {"t": t, "objects": objects, "tips": tips, "surface_mm": surface}


def resting(xy, size=BLOCK):
    return (xy[0], xy[1], TABLE_TOP_Z + size[2]/2)


T_START = resting((.05, .25))
D_START = resting((-.10, .28))
REGION = {"id": "z1", "label": "green zone", "center_m": [.15, .25], "half_size_m": [.05, .05], "yaw_rad": 0.}


def build(frames):
    """Frames of (target dict, tip) with a still distractor, as a trace."""
    trace = []
    for i, (target, tip) in enumerate(frames):
        trace.append(sample(round(i*DT, 6), {"t1": target, "d1": obj(D_START)}, tip))
    return trace


def idle(n=10):
    return build([(obj(T_START), (.05, .25, .20))]*n)


def touch_frames(contact_samples=4, push_mm=0.):
    above = (.05, .25, T_START[2] + .02 + .03)
    on_top = (.05, .25, T_START[2] + .02 + .002)
    frames = [(obj(T_START), above)]*3
    moved = (T_START[0] + push_mm/1000, T_START[1], T_START[2])
    frames += [(obj(moved, force=.3), on_top)]*contact_samples
    frames += [(obj(moved), above)]*3
    return frames


def pick_frames(*, lift_mm=40., hold_samples=40, carry_to=(.15, .25), propped=False, others=None):
    """Approach, grasp, lift, carry to `carry_to`, set down, release."""
    grip = dict(jaws=(1., 1.), force=2.)
    frames = [(obj(T_START), (.05, .25, .1))]*2
    frames += [(obj(T_START, **grip, touching=("right", "table")), (.05, .25, T_START[2]))]*3
    path = np.linspace(0, 1, hold_samples)
    end = np.array(resting(carry_to))
    for k in path:
        xy = (1 - k)*np.array(T_START[:2]) + k*end[:2]
        pos = (xy[0], xy[1], T_START[2] + lift_mm/1000)
        touching = ("right", "o-stack") if propped else ("right",)
        frames.append((obj(pos, **grip, touching=touching), (pos[0], pos[1], pos[2])))
    frames += [(obj(end, **grip, touching=("right", "table")), tuple(end))]*3
    frames += [(obj(end), (end[0], end[1], end[2] + .06))]*5
    return frames


def score(frames_or_trace, goal, task="place_block", declared="t1", others_moved_mm=0.):
    trace = frames_or_trace if isinstance(frames_or_trace[0], dict) else build(frames_or_trace)
    if others_moved_mm:
        last = trace[-1]["objects"]["d1"]
        last["pos"] = [last["pos"][0] + others_moved_mm/1000, *last["pos"][1:]]
    return ladder.score(trace, goal, TASKS[task].required_stages, declared)


PLACE = dict(kind="in_region", target="t1", region=REGION)
TOUCH = dict(kind="touch", target="t1")


def test_an_idle_trace_scores_zero():
    result = score(idle(), TOUCH, "touch_block", declared=None)
    assert result["score"] == 0
    assert result["stages"] == {1: False, 2: False, 3: False, 4: None, 5: None, 6: False, 7: False}
    assert result["details"]["chosen_by"] == "none"


def test_a_clean_touch_reaches_the_top_and_skips_unrequired_stages():
    result = score(touch_frames(), TOUCH, "touch_block", declared=None)
    assert result["details"]["chosen"] == "t1" and result["details"]["chosen_by"] == "first approached"
    assert result["stages"] == {1: True, 2: True, 3: True, 4: None, 5: None, 6: True, 7: True}
    assert result["score"] == 7


def test_contact_needs_three_consecutive_samples():
    result = score(touch_frames(contact_samples=2), TOUCH, "touch_block")
    assert result["stages"][2] and not result["stages"][3]
    assert result["score"] == 2


def test_a_shove_is_a_loose_touch_but_not_a_strict_one():
    result = score(touch_frames(push_mm=20.), TOUCH, "touch_block")
    assert result["stages"][6] and not result["stages"][7]
    assert result["score"] == 6


def test_choosing_the_wrong_object_stops_the_ladder_at_zero():
    result = score(pick_frames(), PLACE, declared="d1")
    assert result["stages"][1] is False
    assert all(result["stages"][s] for s in range(2, 8))
    assert result["score"] == 0


def test_pick_and_place_reaches_stage_seven():
    result = score(pick_frames(), PLACE)
    assert result["stages"] == {s: True for s in range(1, 8)}
    assert result["score"] == 7
    carry = result["details"]["carry"]
    assert carry["hand"] == "right" and carry["held_s"] >= ladder.HOLD_S and carry["carried_mm"] >= ladder.CARRY_MM


def test_a_short_low_or_propped_hold_is_not_a_grasp():
    for frames in (pick_frames(hold_samples=10),                  # 0.18 s
                   pick_frames(lift_mm=10.),                      # under 15 mm
                   pick_frames(propped=True),                     # touching something else
                   pick_frames(lift_mm=20., carry_to=(.06, .25))):  # moved 22 mm in all
        result = score(frames, PLACE)
        assert result["stages"][4] and not result["stages"][5]
        assert result["score"] == 4


def test_a_missed_zone_or_a_disturbed_neighbour_fails_placement():
    outside = score(pick_frames(carry_to=(.22, .25)), PLACE)
    assert outside["stages"][5] and not outside["stages"][6] and outside["score"] == 5
    straddling = score(pick_frames(carry_to=(.19, .25)), PLACE)   # centre in, an edge out
    assert straddling["stages"][6] and not straddling["stages"][7] and straddling["score"] == 6
    assert straddling["details"]["strict"]["corners_inside"] < 8
    bumped = score(pick_frames(), PLACE, others_moved_mm=12.)
    assert bumped["stages"][6] and not bumped["stages"][7]
    assert bumped["details"]["final"]["others_still"] is False


def test_holding_on_at_the_end_is_not_released():
    trace = build(pick_frames())
    end = trace[-1]["objects"]["t1"]
    end["force"]["right"], end["touching"] = .5, ["right", "table"]
    result = score(trace, PLACE)
    assert result["stages"][6] and not result["stages"][7]
    assert result["details"]["final"]["released"] is False


def push_goal(direction=(1, 0)):
    return dict(kind="push", target="t1", direction_xy=list(direction), distance_mm=50.)


def push_frames(along_mm, across_mm=0.):
    start = np.array(T_START)
    frames = [(obj(T_START), tuple(start + [-.03, 0, 0]))]*3
    for k in np.linspace(0, 1, 20):
        pos = start + [k*along_mm/1000, k*across_mm/1000, 0]
        frames.append((obj(pos, force=.5), tuple(pos + [-.025, 0, 0])))
    frames += [(obj(pos), tuple(pos + [-.05, 0, .05]))]*3
    return frames


@pytest.mark.parametrize("along, across, expected", [
    (50., 0., 7), (60., 8., 7), (30., 0., 6), (50., 30., 4), (5., 0., 3),
])
def test_push_scores_by_distance_along_and_across(along, across, expected):
    assert score(push_frames(along, across), push_goal(), "push_block")["score"] == expected


def test_push_direction_matters():
    result = score(push_frames(50.), push_goal((-1, 0)), "push_block")
    assert result["stages"][4] and not result["stages"][6]
    assert result["details"]["loose"]["along_mm"] == pytest.approx(-50., abs=.1)


def test_a_tipped_target_is_not_strictly_placed():
    trace = build(pick_frames())
    trace[-1]["objects"]["t1"]["tilt_deg"] = 30.
    assert score(trace, PLACE)["stages"][7] is False


def test_region_and_corner_helpers():
    rotated = dict(REGION, yaw_rad=math.radians(45))
    assert ladder.in_region([[.15, .25]], rotated)[0]
    assert ladder.in_region([[.15 + .06, .25]], rotated)[0]       # inside along the diagonal
    assert not ladder.in_region([[.15 + .06, .25 + .06]], rotated)[0]
    corners = ladder.corners_xy(obj(resting((0., .2)), yaw=math.radians(90)))
    assert corners.shape == (8, 2)
    assert np.allclose(np.sort(np.unique(np.round(corners[:, 0], 6))), [-.02, .02])


def test_runs_bridge_short_gaps():
    mask = [0, 1, 1, 0, 1, 0, 0, 0, 1]
    assert ladder._runs(mask) == [(1, 2), (4, 4), (8, 8)]
    assert ladder._runs(mask, max_gap=1) == [(1, 4), (8, 8)]
    assert ladder._runs([]) == []


def test_wilson_interval():
    rate, low, high = wilson(10, 20)
    assert rate == .5 and low == pytest.approx(.2993, abs=1e-3) and high == pytest.approx(.7007, abs=1e-3)
    assert wilson(0, 20)[1] == 0. and wilson(20, 20)[2] == 1.
    assert wilson(0, 0) == (None, None, None)


def test_seed_ranges():
    assert parse_seeds("0-3") == [0, 1, 2, 3]
    assert parse_seeds("5,1-2, 9") == [1, 2, 5, 9]
    with pytest.raises(ValueError):
        parse_seeds("")
    with pytest.raises(ValueError):
        parse_seeds("4-2")


def test_summary_counts_reached_stages_only_where_required():
    def result(task, score_value, stages):
        return dict(task=task, seed=0, score=score_value, required_stages=list(TASKS[task].required_stages),
                    stages={str(s): stages.get(s) for s in range(1, 8)}, sim_time_s=1., wall_s=.1,
                    calls={"command": 2}, error=None)
    rows = [result("touch_block", 7, {1: True, 2: True, 3: True, 6: True, 7: True}),
            result("touch_block", 2, {1: True, 2: True, 3: False, 6: False, 7: False}),
            dict(task="touch_block", seed=9, score=None, infra_error="boom")]
    summary = summarize(rows)
    touch = summary["touch_block"]
    assert touch["n"] == 2 and touch["mean_score"] == 4.5
    assert touch["reached"][3]["k"] == 1 and touch["reached"][3]["n"] == 2
    assert touch["reached"][4]["n"] == 0 and touch["stage_true"][4]["n"] == 0
    assert touch["score_counts"]["7"] == 1 and touch["calls_per_episode"] == {"command": 2.}
    assert summary["overall"]["n"] == 2


def test_the_summary_reports_how_long_full_successes_took():
    from eval.runner import format_summary, summarize
    def row(score, sim_s):
        return dict(task="slide_book", seed=0, score=score, sim_time_s=sim_s, wall_s=1., budget_s=120.,
                    required_stages=[1, 2, 3, 4, 6, 7], stages={str(s): True for s in range(1, 8)}, calls={})
    summary = summarize([row(7, 60.), row(7, 90.), row(7, 117.), row(4, 120.)])
    assert summary["slide_book"]["time_to_success_s"] == dict(n=3, median=90., min=60., max=117.)
    assert summary["slide_book"]["budget_s"] == [120.]
    assert "| slide_book | 0 0 0 0 1 0 0 3 | 3/4 | 90.0 (60.0-117.0) | 120 |" in format_summary(summary)


def test_book_budgets_leave_room_for_several_pushes():
    from eval.tasks import TASKS
    assert TASKS["slide_book"].budget_s == 120. and TASKS["unstack_book"].budget_s == 150.
