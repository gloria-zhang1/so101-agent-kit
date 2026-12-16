"""Shared contracts, scene specs, oracle perception and per-hand indices (WS0)."""

import json

import numpy as np
import pytest

from sim_assets import live_sim
from harness import contracts
from harness.contracts import (HANDS, REASON_CODES, failure, reason_code, success, validate_object_state,
                               validate_region, validate_skill_result)
from sim_assets.live_sim import LiveSim
from motion import dls
from motion.arm_index import ArmIndex
from perception.oracle import OraclePerception
from sim_assets.objects import TABLE_TOP_Z, BoxSpec, RegionSpec, SceneSpec, resting_center
from sim_assets.mujoco_station import SIDES


BLOCK = (.04, .04, .04)


def scene():
    return SceneSpec("test", objects=(BoxSpec("q1", "red block", BLOCK, resting_center((.05, .25), BLOCK), yaw_rad=.3),
                                      BoxSpec("q2", "flat box", (.12, .08, .02), resting_center((-.08, .30), (.12, .08, .02)))),
                     regions=(RegionSpec("z1", "green zone", (0., .20), (.05, .04)),))


def test_hands_match_station_sides():
    assert HANDS == tuple(SIDES)
    assert contracts.check_hand("left") == "left"
    with pytest.raises(ValueError):
        contracts.check_hand("both")


def test_skill_results_carry_a_reason_code_only_on_failure():
    ok = validate_skill_result(success(lifted_mm=21.0))
    assert ok == {"ok": True, "reason": None, "measurements": {"lifted_mm": 21.0}}
    bad = validate_skill_result(failure("slipped", "The object stayed on the table.", gap_mm=3.0))
    assert reason_code(bad) == "slipped" and bad["measurements"] == {"gap_mm": 3.0}
    assert reason_code(ok) is None
    with pytest.raises(ValueError):
        failure("made_up", "Nothing.")
    with pytest.raises(ValueError):
        failure("slipped", "  ")
    with pytest.raises(ValueError):
        validate_skill_result({"ok": True, "reason": "missed: x", "measurements": {}})
    assert len(set(REASON_CODES)) == len(REASON_CODES)


def test_skill_results_are_json_safe_even_with_numpy_values():
    # A push once reported lifted=numpy.bool_(False); logging the rehearsal crashed the episode.
    import json
    import numpy as np
    result = failure("timeout", "Ran out of time.", lifted=np.bool_(False), at=np.array([1., 2.]),
                     nested={"n": np.int64(3), "pair": (np.float32(.5), 1)})
    assert json.loads(json.dumps(result))["measurements"] == {"lifted": False, "at": [1., 2.],
                                                              "nested": {"n": 3, "pair": [.5, 1]}}


def test_unit_conversion_round_trips():
    assert contracts.to_mm([.1234, -.01, 0]) == [123.4, -10.0, 0.0]
    assert contracts.to_m([123.4, -10]) == pytest.approx([.1234, -.01])


@pytest.mark.mujoco
def test_scene_spec_builds_objects_resting_on_the_table():
    spec = scene()
    sim = LiveSim(scene=spec)
    assert sim.scene_name == "test"
    meta = sim.scene_metadata
    assert set(meta["objects"]) == {"q1", "q2"} and set(meta["regions"]) == {"z1"}
    assert meta["table_z_m"] == TABLE_TOP_Z
    z = sim.data.body("obj_q1").xpos[2]
    assert abs(z - (TABLE_TOP_Z + BLOCK[2]/2)) < .002
    with pytest.raises(RuntimeError):
        sim.ground_truth()


def test_scene_ids_must_be_unique():
    with pytest.raises(ValueError):
        SceneSpec("dup", objects=(BoxSpec("a", "x", BLOCK, (0, .2, .01)),),
                  regions=(RegionSpec("a", "y", (0, .2), (.02, .02)),))


@pytest.mark.mujoco
def test_oracle_reports_valid_noisy_states_and_nothing_privileged():
    sim = LiveSim(scene=scene())
    perception = OraclePerception(sim, rng=np.random.default_rng(3))
    snap = perception.snapshot()
    json.dumps(snap)  # plain JSON for the run-time model
    assert snap["source"] == "sim-oracle" and snap["frame"] == "station"
    assert [o["id"] for o in snap["objects"]] == ["q1", "q2"]
    for obj in snap["objects"]:
        validate_object_state(obj)
        assert obj["resting_on"] == "table" and obj["source"] == "sim-oracle"
    for region in snap["regions"]:
        validate_region(region)
    true_center = 1000 * sim.data.body("obj_q1").xpos
    errors = np.array([np.subtract(perception.track("q1")["center_mm"], true_center) for _ in range(400)])
    assert np.all(abs(errors.mean(axis=0)) < 1.)
    assert np.all(abs(errors.std(axis=0) - 3.) < .6)
    assert perception.track("nope") is None
    hidden = OraclePerception(sim, dropout=1.)
    assert hidden.snapshot()["objects"] == [] and hidden.track("q1") is None


@pytest.mark.mujoco
def test_oracle_is_reproducible_for_a_seed():
    sim = LiveSim(scene=scene())
    first = OraclePerception(sim, rng=np.random.default_rng(7)).snapshot()
    second = OraclePerception(sim, rng=np.random.default_rng(7)).snapshot()
    assert first == second


@pytest.mark.mujoco
def test_oracle_describes_the_original_book_scene():
    sim = LiveSim()
    objects = OraclePerception(sim).snapshot()["objects"]
    assert len(objects) == 4
    by_label = {o["label"]: o for o in objects}
    for side in SIDES:
        book = by_label[f"top book on the {side} stack"]
        stack = by_label[f"lower stack on the {side}"]
        assert book["resting_on"] == stack["id"] and stack["resting_on"] == "table"


@pytest.mark.mujoco
def test_arm_index_matches_live_sim_feedback():
    sim = LiveSim(scene=scene())
    diagnostics = sim.diagnostics()
    for hand in HANDS:
        arm = ArmIndex(sim.model, hand)
        np.testing.assert_allclose(arm.site_xyz(sim.data), diagnostics["tool_xyz_m"][hand])
        assert abs(1000*arm.tip_gap(sim.data) - diagnostics["grippers"][hand]["tip_gap_mm"]) < .02
        assert arm.owns_body(arm.gripper_body)
        other = ArmIndex(sim.model, "right" if hand == "left" else "left")
        assert not arm.owns_body(other.gripper_body)
        assert arm.body_contacts(sim.data, sim.model.body("obj_q1").id) == []
        assert abs(np.linalg.norm(arm.tool_forward(sim.data)) - 1) < 1e-9


def test_live_sim_reexports_the_motion_solver():
    assert live_sim._bounded_dls is dls.bounded_dls
    assert live_sim._consistent_bounds is dls.consistent_bounds
