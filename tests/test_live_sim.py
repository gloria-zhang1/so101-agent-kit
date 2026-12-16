import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from sim_assets.live_sim import LiveSim, _bounded_dls


def hand(x=0., y=0., z=0., grip="hold"):
    return dict(velocity_mm_s=[x,y,z], grip=grip)


def tools_mm(station):
    return 1000 * np.array(list(station.diagnostics()["tool_xyz_m"].values()))


def test_two_hands_move_then_one_reverses_and_one_holds():
    with LiveSim() as sim:
        before = tools_mm(sim)
        sim.command({"left": hand(y=15, grip="close"), "right": hand(z=20, grip="open")}, 2.)
        sim.tick(1.)
        first = tools_mm(sim)
        assert (first-before)[0,1] == pytest.approx(15, abs=2)
        assert (first-before)[1,2] == pytest.approx(20, abs=2)
        assert sim.diagnostics()["joints"]["left"]["gripper"] < sim.diagnostics()["joints"]["right"]["gripper"]
        sim.command({"left": hand(y=-15)}, 1.)
        sim.tick(2.)
        second = tools_mm(sim)
        assert (second-first)[0,1] == pytest.approx(-15, abs=2)
        assert np.linalg.norm((second-first)[1]) < 1.
        assert not sim.diagnostics()["active"]
        sim.tick(2.)
        assert np.max(abs(tools_mm(sim)-second)) < .1


def test_command_limits_atomic_validation_and_stop():
    with LiveSim() as sim:
        sim.command({"left":hand(z=10)},6.)
        sim.tick(.1)
        remaining = sim.diagnostics()["remaining_s"]
        for bad, horizon in ((hand(x=31),1.),(hand(x=16),6.),(hand(x=True),1.),(hand(x=float("nan")),1.)):
            with pytest.raises(ValueError):
                sim.command({"right":hand(), "left":bad},horizon)
            assert sim.diagnostics()["remaining_s"] == remaining
        sim.stop()
        start = tools_mm(sim)
        sim.tick(1)
        assert np.max(abs(tools_mm(sim)-start)) < 1.
        assert not sim.diagnostics()["active"]
        assert sim.model.joint("right_book").type[0] == mujoco.mjtJoint.mjJNT_FREE
        assert "books" in sim.ground_truth() and "books" not in sim.diagnostics()


def test_bounded_solve_handles_locked_joints_and_zero_jacobian():
    jac = np.array([[1., 1., 0.], [0., 1., 1.], [0., 0., 0.]])
    lower, upper = np.array([0., -.5, .2]), np.array([0., .5, .2])
    result = _bounded_dls(jac, np.array([1., 1., 0.]), lower, upper)
    np.testing.assert_allclose(result, [0., .5, .2])
    np.testing.assert_allclose(_bounded_dls(np.zeros((3,3)), np.ones(3), lower, upper), [0., 0., .2])
    assert _bounded_dls(np.empty((3,0)), np.ones(3), np.empty(0), np.empty(0)).size == 0
    np.testing.assert_allclose(_bounded_dls(np.eye(3), np.ones(3), np.ones(3)+1e-13, np.ones(3)), 1.)
    with pytest.raises(RuntimeError, match="No joint increment"):
        _bounded_dls(jac, np.zeros(3), np.ones(3), np.zeros(3))


def test_bounded_solve_satisfies_optimality_with_optional_free_wrists():
    random = np.random.default_rng(7)
    for count in (3, 5):
        for _ in range(12):
            jac = random.normal(size=(3,count))*.12
            velocity = random.normal(size=3)*.03
            lower, upper = -random.random(count)*.73, random.random(count)*.73
            value = _bounded_dls(jac, velocity, lower, upper)
            gradient = jac.T @ (jac @ value-velocity)+.012**2*value
            assert np.all(value >= lower) and np.all(value <= upper)
            free = (value > lower+1e-9) & (value < upper-1e-9)
            assert np.max(abs(gradient[free]), initial=0) < 1e-9
            assert np.all(gradient[value <= lower+1e-9] >= -1e-9)
            assert np.all(gradient[value >= upper-1e-9] <= 1e-9)


def test_tip_gap_changes_with_jaw_motion_and_camera_axes_are_unit_vectors():
    with LiveSim() as sim:
        initial = sim.diagnostics()["grippers"]
        assert not initial["left"]["fixed_jaw_contact"] and not initial["left"]["moving_jaw_contact"]
        sim.command({"left": hand(grip="close"), "right": hand(grip="open")}, .4)
        sim.tick(.4)
        updated = sim.diagnostics()["grippers"]
        assert updated["left"]["tip_gap_mm"] < initial["left"]["tip_gap_mm"] - 5
        assert updated["right"]["tip_gap_mm"] > initial["right"]["tip_gap_mm"] + 5
        for info in updated.values():
            axes = np.array([info[key] for key in ("image_right_world", "image_down_world", "camera_forward_world")])
            np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=.0003)


@pytest.mark.parametrize(("jaw", "sign"), [("fixed", -1.), ("moving", 1.)])
def test_individual_contact_against_free_book_and_own_arm_exclusion(jaw, sign):
    with LiveSim() as sim:
        gripper = sim.data.body("left_gripper").xmat.reshape(3, 3)
        front = sim.data.geom(f"left_{jaw}_jaw_sph_tip1")
        # Set up one reproducible contact against a free test book. Its thin
        # dimension points along the opening axis. The opposite finger is clear.
        book = sim.data.joint("left_book")
        book.qpos[:3] = front.xpos + sign * .007 * gripper[:, 0]
        rotation = gripper @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        mujoco.mju_mat2Quat(book.qpos[3:], rotation.ravel())
        mujoco.mj_forward(sim.model, sim.data)
        info = sim.diagnostics()["grippers"]["left"]
        other = "moving" if jaw == "fixed" else "fixed"
        assert info[f"{jaw}_jaw_contact"] and not info[f"{other}_jaw_contact"]
        own_geom = sim.model.geom(f"left_{other}_jaw_sph_tip1").id
        assert sim._jaw_contact(front.id, own_geom, front.xpos) is None
