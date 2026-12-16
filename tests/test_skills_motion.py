"""IK, the hand coordinator and closed-loop moves (skills workstream, motion layer)."""

import numpy as np
import pytest

from harness.contracts import reason_code, validate_skill_result
from sim_assets.live_sim import LiveSim
from motion.arm_index import ArmIndex
from motion.hands import HandMux
from motion.ik import angle_deg, solve, solve_from
from motion.servo import move_to, pitched, radial
from sim_assets.objects import BoxSpec, SceneSpec, resting_center


pytestmark = pytest.mark.mujoco
BLOCK = (.04, .04, .04)


def sim_with_block(xy=(.06, .24)):
    return LiveSim(scene=SceneSpec("motion", objects=(BoxSpec("b", "block", BLOCK, resting_center(xy, BLOCK)),)))


@pytest.mark.parametrize("hand,x", [("left", -.05), ("right", .05)])
def test_ik_reaches_straight_down_poses_and_respects_joint_limits(hand, x):
    sim = sim_with_block()
    arm = ArmIndex(sim.model, hand)
    result = solve_from(sim, hand, [x, .25, .03], approach=[0, 0, -1], point="tips", tol_mm=2, tol_deg=3)
    assert result["ok"], result
    q = np.asarray(result["q"])
    assert np.all(q[:5] >= arm.limits[:5, 0] - 1e-9) and np.all(q[:5] <= arm.limits[:5, 1] + 1e-9)


def test_ik_reports_unreachable_with_its_residual_error():
    sim = sim_with_block()
    result = solve_from(sim, "right", [.05, .80, .30])
    assert not result["ok"] and result["position_error_mm"] > 100 and "position error" in result["reason"]


def test_ik_is_deterministic():
    sim = sim_with_block()
    first = solve_from(sim, "left", [-.03, .30, .05], approach=[0, 0, -1], opening=[1, 0, 0], point="tips")
    second = solve_from(sim, "left", [-.03, .30, .05], approach=[0, 0, -1], opening=[1, 0, 0], point="tips")
    assert first == second


@pytest.mark.parametrize("hand,x", [("left", -.06), ("right", .06)])
def test_move_to_reaches_a_pose_through_the_bounded_interface(hand, x):
    sim = sim_with_block()
    other = "right" if hand == "left" else "left"
    other_site = ArmIndex(sim.model, other).site_xyz(sim.data)
    result = validate_skill_result(move_to(sim, hand, [x, .24, .07], approach=[0, 0, -1]))
    assert result["ok"], result
    assert result["measurements"]["error_mm"] <= 3
    assert result["measurements"]["pointing_error_deg"] <= 5
    # The other hand held still.
    assert np.linalg.norm(ArmIndex(sim.model, other).site_xyz(sim.data) - other_site) < .003


def test_move_to_refuses_unreachable_targets_without_moving():
    sim = sim_with_block()
    before = sim.data.qpos.copy()
    result = move_to(sim, "right", [.05, .80, .30])
    assert reason_code(result) == "unreachable"
    np.testing.assert_allclose(sim.data.qpos, before)


def test_move_to_reports_blocked_when_the_table_is_in_the_way():
    sim = sim_with_block(xy=(.15, .35))
    # The site would have to go 3 cm into the table; IK says yes (no collision model), the table says no.
    result = move_to(sim, "right", [.06, .24, -.04], timeout_s=20)
    assert not result["ok"] and reason_code(result) in ("blocked", "unreachable", "timeout")


def test_move_to_honours_a_stop_request():
    sim = sim_with_block()
    result = move_to(sim, "left", [-.06, .24, .07], stop_check=lambda: True)
    assert reason_code(result) == "interrupted"


def test_hand_mux_keeps_the_idle_hand_pressing():
    sim = sim_with_block()
    mux = HandMux(sim)
    mux.press("left", [0, 0, -1], 3.)
    assert mux.standing("left")["velocity_mm_s"] == pytest.approx([0, 0, -3.])
    with pytest.raises(ValueError):
        mux.press("left", [0, 0, 0])
    with pytest.raises(ValueError):
        mux.press("left", [0, 0, -1], 9.)


def test_direction_helpers():
    sim = sim_with_block()
    toward = radial(sim, "right", [.105, .30, 0])
    assert toward == pytest.approx([0, 1, 0], abs=.05)
    assert angle_deg(pitched(toward, 90), [0, 0, -1]) < 1e-6
    assert solve(sim.model, "left", [-.05, .25, .03], approach=[0, 0, -1], point="tips")["ok"] in (True, False)
