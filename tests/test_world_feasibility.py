"""Feasibility: facts about one object and goal, then a verdict that informs the planner.

Each verdict has a synthetic scene. Most use the real reach map; one uses a
small hand-made map to exercise the "push it into reach first" branch.
"""

import json

import numpy as np
import pytest

from harness.contracts import HANDS, VERDICTS, validate_object_state, validate_region
from world.embodiment import embodiment_card
from world.feasibility import assess
from world.reach_map import DIRECTION_NAMES, ReachMap, bare_station_model, direction_bit


TABLE = -10.


def box(object_id, xy, size, *, yaw=0., resting_on="table", z=None):
    center = [float(xy[0]), float(xy[1]), TABLE + size[2]/2 if z is None else z]
    return validate_object_state(dict(
        id=object_id, label="box", kind="object", frame="station", center_mm=center, yaw_deg=yaw,
        tilt_deg=0., size_mm=[float(v) for v in size], resting_on=resting_on, uncertainty_mm=3.,
        stamp_s=0., source="test"))


@pytest.fixture(scope="module")
def model():
    return bare_station_model()


@pytest.fixture(scope="module")
def card(model):
    return embodiment_card(model)


@pytest.fixture(scope="module")
def reach(model):
    return ReachMap.load_or_build(model)


def check_shape(result):
    json.dumps(result, allow_nan=False)
    keys = list(result)
    assert keys.index("facts") < keys.index("verdict") < keys.index("reason")
    assert result["verdict"] in VERDICTS
    assert result["reason"].endswith(".") and len(result["reason"].split(".")) == 2
    facts = result["facts"]
    for key in ("reachable_by", "top_grasp_by", "fits_jaw", "push_dirs_by_hand", "blocked_by"):
        assert key in facts
    assert set(facts["fits_jaw"]) >= {"x", "y", "z"}
    return result


@pytest.mark.mujoco
@pytest.mark.slow
def test_small_block_beside_one_hand_is_doable(card, reach):
    result = check_shape(assess([box("a", (-150, 280), (40, 40, 40))], "a", {"kind": "pick"}, card, reach))
    facts = result["facts"]
    assert result["verdict"] == "doable"
    assert facts["top_grasp_by"] == ["left"] and facts["reachable_by"] == ["left"]
    assert facts["fits_jaw"]["x"] and facts["fits_jaw"]["y"] and facts["blocked_by"] == []
    assert facts["push_dirs_by_hand"]["right"] == [] and facts["push_dirs_by_hand"]["left"]
    assert "left" in result["reason"]


@pytest.mark.mujoco
@pytest.mark.slow
def test_box_wider_than_the_jaw_needs_two_hands(card, reach):
    result = check_shape(assess([box("w", (0, 260), (150, 150, 40))], "w", None, card, reach))
    facts = result["facts"]
    assert not facts["fits_jaw"]["x"] and not facts["fits_jaw"]["y"]
    assert facts["top_grasp_by"] == [] and facts["reachable_by"] == list(HANDS)
    assert result["verdict"] == "two_hands"


@pytest.mark.mujoco
@pytest.mark.slow
def test_jaw_fit_uses_the_opening_usable_from_above(card, reach):
    # 100 mm is under the 132 mm maximum but over the ~81 mm a grasp from above can use.
    result = check_shape(assess([box("m", (0, 260), (100, 100, 40))], "m", None, card, reach))
    fits = result["facts"]["fits_jaw"]
    assert fits["open_mm"] == card["hands"]["left"]["jaw_gap_mm"]["usable_from_above"]
    assert not fits["x"] and not fits["y"]
    assert result["verdict"] == "two_hands"
    narrow = assess([box("n", (0, 260), (60, 100, 40))], "n", None, card, reach)["facts"]["fits_jaw"]
    assert narrow["x"] and not narrow["y"]


@pytest.mark.mujoco
@pytest.mark.slow
def test_goal_beyond_the_grasping_hand_needs_a_handover(card, reach):
    region = validate_region(dict(id="z1", label="zone", center_mm=[380., 200., TABLE],
                                  half_size_mm=[50., 40.], yaw_deg=0.))
    result = check_shape(assess([box("h", (-380, 200), (40, 40, 40))], "h",
                                {"kind": "place", "region": region}, card, reach))
    facts = result["facts"]
    assert facts["top_grasp_by"] == ["left"] and facts["region_reachable_by"] == ["right"]
    assert result["verdict"] == "two_hands"
    assert facts["handover_mm"] is not None and reach.reachable_by(facts["handover_mm"]) == list(HANDS)


@pytest.mark.mujoco
@pytest.mark.slow
def test_object_under_another_needs_a_first_move(card, reach):
    lower = box("b", (-150, 280), (60, 60, 40))
    upper = box("c", (-150, 280), (40, 40, 30), resting_on="b", z=TABLE+40+15)
    result = check_shape(assess([lower, upper], "b", {"kind": "pick"}, card, reach))
    assert result["facts"]["blocked_by"] == ["c"]
    assert result["verdict"] == "needs_first_move" and "c" in result["reason"]
    # Perception may not say what rests on what; the geometry still shows it.
    unlabelled = dict(upper, resting_on=None)
    assert assess([lower, unlabelled], "b", None, card, reach)["facts"]["blocked_by"] == ["c"]
    beside = box("d", (-50, 280), (40, 40, 30), resting_on=None, z=TABLE+40+15)
    assert assess([lower, beside], "b", None, card, reach)["facts"]["blocked_by"] == []


@pytest.mark.mujoco
@pytest.mark.slow
def test_object_out_of_reach_is_not_doable(card, reach):
    result = check_shape(assess([box("f", (0, 1000), (40, 40, 40))], "f", {"kind": "pick"}, card, reach))
    facts = result["facts"]
    assert facts["reachable_by"] == [] and facts["top_grasp_by"] == []
    assert facts["push_dirs_by_hand"] == {hand: [] for hand in HANDS}
    assert result["verdict"] == "not_doable"


@pytest.mark.mujoco
@pytest.mark.slow
def test_push_goal_within_one_hand_is_doable(card, reach):
    result = check_shape(assess([box("q", (-150, 250), (40, 40, 40))], "q",
                                {"kind": "push", "to_mm": [-150, 320]}, card, reach))
    assert result["verdict"] == "doable" and "+y" in result["reason"]


@pytest.mark.mujoco
def test_unknown_target_is_not_doable(card, reach):
    result = assess([box("a", (-150, 280), (40, 40, 40))], "zz", None, card, reach)
    assert result["verdict"] == "not_doable" and "zz" in result["reason"]
    with pytest.raises(ValueError):
        assess([], "a", {"kind": "throw"}, card, reach)
    with pytest.raises(ValueError):
        assess([], "a", {"kind": "place"}, card, reach)


# ----- a small hand-made map for the push-first branch --------------------------------

def tiny_map():
    """Left hand only. It reaches straight down only for y >= 200 mm, but can come in
    along +y (level or tilted down) anywhere from y = 100 to 300 mm."""
    origin = np.array([-.300, .000, -.010])
    shape = (60, 50, 20)
    centers_y = 1000*(origin[1] + (np.arange(shape[1])+.5)*.010)
    left = np.zeros(shape, np.uint32)
    along = np.uint32((1 << DIRECTION_NAMES.index("+y")) | (1 << DIRECTION_NAMES.index("+y-z")))
    down = np.uint32(1 << direction_bit("down"))
    left[:30, (centers_y >= 100) & (centers_y <= 300), :] |= along
    left[:30, (centers_y >= 200) & (centers_y <= 400), :] |= down
    masks = {"left": left, "right": np.zeros(shape, np.uint32)}
    return ReachMap(masks, origin, .010, "tiny", {})


def tiny_card():
    hand = dict(jaw_gap_mm=dict(closed=2.6, open=131.9),
                site_to_fingertips=dict(ready=dict(forward_mm=2.0)))
    return dict(table_top_z_mm=TABLE, hands={h: hand for h in HANDS})


def test_push_into_reach_first_on_a_hand_made_map():
    result = check_shape(assess([box("p", (-150, 170), (40, 40, 40))], "p", {"kind": "pick"},
                                tiny_card(), tiny_map()))
    facts = result["facts"]
    assert facts["top_grasp_by"] == [] and facts["reachable_by"] == ["left"]
    assert facts["push_dirs_by_hand"] == {"left": ["+y"], "right": []}
    assert result["verdict"] == "needs_first_move"
    assert result["reason"] == "The left hand can push it +y by 50 mm first, so a hand can take it from above."


def test_hand_made_map_answers_like_a_built_one():
    reach = tiny_map()
    assert reach.reachable_by([-150, 250, 20], "down") == ["left"]
    assert reach.reachable_by([-150, 150, 20], "down") == []
    failure = reach.can_reach("left", [-150, 150, 20], "down")
    assert failure["measurements"]["distance_mm"] == pytest.approx(55, abs=1)
