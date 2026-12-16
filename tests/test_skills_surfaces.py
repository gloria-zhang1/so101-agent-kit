"""Wrist-roll intent and the gripper's flat faces: surfaces, IK aiming, and the skills that use them.

Checks against simulator truth live here in the tests, never inside the skills.
"""

import json
import math

import numpy as np
import pytest

from harness.contracts import reason_code, validate_skill_result
from sim_assets.live_sim import LiveSim
from motion.arm_index import ArmIndex
from motion.hand_surfaces import describe_surfaces, hand_surfaces
from motion.ik import angle_deg, opening_axis, solve_from
from perception.oracle import OraclePerception
from sim_assets.objects import BoxSpec, RegionSpec, SceneSpec, resting_center
from skills import manipulation as m
from skills.context import SkillContext
from skills.registry import REGISTRY


pytestmark = [pytest.mark.mujoco, pytest.mark.slow]
SIGN = {"left": -1, "right": 1}


def station(hand, size, seed=0, extra=(), zone=None):
    rng = np.random.default_rng([seed, SIGN[hand] + 2])
    xy = (SIGN[hand] * rng.uniform(.04, .09), rng.uniform(.22, .28))
    regions = (RegionSpec("z1", "zone", zone or (SIGN[hand] * .015, .235), (.07, .045)),)
    spec = SceneSpec("surfaces", objects=(BoxSpec("t1", "box", size, resting_center(xy, size),
                                                  yaw_rad=rng.uniform(-.5, .5)), *extra), regions=regions)
    sim = LiveSim(scene=spec)
    perception = OraclePerception(sim, rng=np.random.default_rng(seed))
    return sim, perception, SkillContext(sim, perception)


def yaw_deg(sim, object_id="t1"):
    rot = sim.data.body(f"obj_{object_id}").xmat.reshape(3, 3)
    return math.degrees(math.atan2(rot[1, 0], rot[0, 0]))


@pytest.mark.parametrize("hand", list(SIGN))
def test_the_fixed_jaw_back_is_a_flat_face_opposite_the_jaw_opening(hand):
    sim = LiveSim()
    arm = ArmIndex(sim.model, hand)
    surfaces = hand_surfaces(sim.model, hand)
    face = surfaces["fixed_jaw_back"]
    assert face.shape == "flat" and face.rigid
    assert face.size_mm[0] == pytest.approx(57, abs=4) and face.size_mm[1] == pytest.approx(20, abs=2)
    _, normal = face.world(sim.data, arm)
    assert angle_deg(normal, -opening_axis(sim.data, arm)) < 5
    assert angle_deg(normal, arm.tool_forward(sim.data)) == pytest.approx(90, abs=5)
    assert not surfaces["moving_jaw_back"].rigid
    json.dumps(describe_surfaces(sim.model, hand))


def test_ik_aims_a_surface_in_a_requested_direction():
    sim = LiveSim()
    face = hand_surfaces(sim.model, "right")["fixed_jaw_back_low"]
    result = solve_from(sim, "right", [.07, .25, .01], approach=[0, 0, -1], facing=[-1, 0, 0], point=face,
                        tol_mm=3, tol_deg=6)
    assert result["ok"], result
    assert result["facing_error_deg"] <= 12
    with pytest.raises(ValueError):
        solve_from(sim, "right", [.07, .25, .01], facing=[-1, 0, 0], point="tips")


@pytest.mark.parametrize("hand", list(SIGN))
def test_turn_wrist_rolls_the_hand_and_its_camera(hand):
    sim, perception, ctx = station(hand, (.04, .04, .04))
    arm = ArmIndex(sim.model, hand)
    axis = arm.tool_forward(sim.data)   # the roll axis

    def across_axis(vector):
        v = np.asarray(vector) - np.dot(vector, axis) * axis
        return v / np.linalg.norm(v)

    before = across_axis(sim.diagnostics()["grippers"][hand]["image_right_world"])
    result = validate_skill_result(m.turn_wrist(ctx, hand, 45))
    assert result["ok"], result
    assert result["measurements"]["turned_deg"] == pytest.approx(45, abs=3)
    # The camera is mounted at an angle to the roll axis; around that axis it turns by the full roll.
    after = across_axis(sim.diagnostics()["grippers"][hand]["image_right_world"])
    assert angle_deg(before, after) == pytest.approx(45, abs=6)


def test_turn_wrist_refuses_to_leave_its_range_without_moving():
    sim, perception, ctx = station("left", (.04, .04, .04))
    assert m.turn_wrist(ctx, "left", 150)["ok"]
    before = sim.data.qpos.copy()
    result = m.turn_wrist(ctx, "left", 40)      # about 190 degrees: past the +163 degree stop
    assert reason_code(result) == "precondition_failed" and "range" in result["reason"]
    np.testing.assert_allclose(sim.data.qpos, before)
    assert reason_code(m.turn_wrist(ctx, "left", 200)) == "precondition_failed"


@pytest.mark.parametrize("hand", list(SIGN))
def test_grasp_closes_across_the_requested_side(hand):
    size = (.05, .03, .025)
    for side, width in (("wide_side", 50), ("narrow_side", 30)):
        held = 0
        for seed in range(3):
            sim, perception, ctx = station(hand, size, seed=seed)
            result = validate_skill_result(m.grasp(ctx, hand, perception.track("t1"), close_across=side))
            if result["ok"]:
                assert result["measurements"]["width_mm"] == pytest.approx(width, abs=8)
                held += 1
        assert held >= 2, (side, held)


def test_too_wide_side_is_refused_before_moving():
    sim, perception, ctx = station("right", (.10, .05, .025))
    before = sim.data.qpos.copy()
    result = m.grasp(ctx, "right", perception.track("t1"), close_across="wide_side")
    assert reason_code(result) == "jaw_range" and "sideways" in result["reason"]
    np.testing.assert_allclose(sim.data.qpos, before)


@pytest.mark.parametrize("hand", list(SIGN))
def test_place_can_turn_the_held_object(hand):
    done = 0
    for seed in range(3):
        sim, perception, ctx = station(hand, (.04, .04, .04), seed=seed)
        grasped = m.grasp(ctx, hand, perception.track("t1"))
        assert grasped["ok"], grasped
        held_yaw = yaw_deg(sim)
        placed = m.place(ctx, hand, perception.snapshot()["regions"][0], turn_deg=90)
        if placed["ok"]:
            # A cube looks the same every 90 degrees, so compare modulo 90; the turn itself
            # is checked by the skill against the heading it measured in the hand.
            error = (yaw_deg(sim) - held_yaw - 90 + 45) % 90 - 45
            assert abs(error) < 20, (seed, error)
            done += 1
    assert done >= 2


@pytest.mark.parametrize("hand", list(SIGN))
def test_flat_face_pushes_sideways_and_never_claims_a_push_that_did_not_happen(hand):
    successes = 0
    for seed in range(4):
        for direction in (0., 180.):
            sim, perception, ctx = station(hand, (.04, .04, .04), seed=seed)
            before = sim.data.body("obj_t1").xpos.copy()
            result = validate_skill_result(m.push(ctx, hand, perception.track("t1"), direction, 50., surface="flat_face"))
            unit = np.array([math.cos(math.radians(direction)), math.sin(math.radians(direction))])
            moved = 1000 * float(np.dot(sim.data.body("obj_t1").xpos[:2] - before[:2], unit))
            if result["ok"]:
                assert moved >= 25, (seed, direction, moved)
                assert result["measurements"]["surface"] == "flat_face"
                successes += 1
    assert successes >= 6   # about 75-90% across runs; never a false claim


def test_flat_face_push_needs_something_tall_enough():
    sim, perception, ctx = station("right", (.06, .06, .008))
    result = m.push(ctx, "right", perception.track("t1"), 0., 40., surface="flat_face")
    assert reason_code(result) == "precondition_failed" and "fingertips" in result["reason"]


@pytest.mark.parametrize("hand", list(SIGN))
@pytest.mark.parametrize("height", [.04, .08])
def test_flat_face_brace_presses_like_a_palm(hand, height):
    tall = (.10, .08, height)
    sim, perception, ctx = station(hand, (.04, .04, .04),
                                   extra=(BoxSpec("s1", "tall box", tall, resting_center((SIGN[hand] * .04, .31), tall)),))
    seen = perception.track("s1")
    top = [*seen["center_mm"][:2], seen["center_mm"][2] + seen["size_mm"][2] / 2]
    result = m.brace(ctx, hand, top, surface="flat_face")
    assert result["ok"], result
    arm = ArmIndex(sim.model, hand)
    assert arm.body_contacts(sim.data, sim.model.body("obj_s1").id), "the hand must really touch the box"


def test_registry_offers_the_new_choices_and_fills_optional_arguments():
    described = {d["name"]: d for d in REGISTRY.describe()}
    assert "turn_wrist" in described
    for name, key in (("grasp", "close_across"), ("place", "turn_deg"), ("push", "surface"), ("brace", "surface")):
        schema = described[name]["parameters"]["properties"][key]
        assert {"type": "null"} in schema["anyOf"]
    sim, perception, ctx = station("left", (.04, .04, .04))
    assert REGISTRY.run(ctx, "turn_wrist", {"hand": "left", "degrees": -30})["ok"]
    with pytest.raises(ValueError):
        REGISTRY.run(ctx, "push", {"hand": "left", "object_id": "t1", "direction_deg": 0})


@pytest.mark.mujoco
def test_a_push_keeps_the_hand_off_what_the_object_stands_on():
    # Pointing down, the hand reaches about 20 mm below the flat face's contact point. Pushing
    # 18-24 mm books with it dragged the fingers along the table or into the stack below.
    import numpy as np
    from eval.env import EvalEnv
    from harness.sim_service import SkillStation
    from motion.hand_surfaces import hand_surfaces
    from motion.ik import solve_from
    from skills import manipulation as m

    env = EvalEnv("slide_book", 2)
    station = SkillStation(env.station, env.perception)
    ctx = station.context
    face = hand_surfaces(ctx.sim.model, "right")["fixed_jaw_back_low"]
    plan = solve_from(ctx.sim, "right", np.array([.12, .25, .02]), approach=np.array([0., 0., -1.]),
                      facing=np.array([-1., 0., 0.]), point=face, tol_mm=3, tol_deg=6)
    assert 15 < m._hand_drop_mm(ctx, "right", plan["q"], face) < 25

    book = m.measure(ctx, env.goal["target"])
    assert book["size_mm"][2] < 28
    hand = "right" if book["center_mm"][0] > 0 else "left"
    flat = m.push(ctx, hand, book, 180. if hand == "right" else 0., 40., surface="flat_face")
    assert flat["reason"].startswith("precondition_failed") and "fingertips" in flat["reason"]
    tips = m.push(ctx, hand, book, 180. if hand == "right" else 0., 40., surface="fingertips")
    assert tips["ok"], tips["reason"]
