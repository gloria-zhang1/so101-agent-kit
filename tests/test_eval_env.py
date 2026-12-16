"""Evaluation episodes in MuJoCo: null policy, teleported goals, determinism, tracing, runner."""

import dataclasses

import mujoco as mj
import numpy as np
import pytest

from eval.baselines import null, velocity_scripted
from eval.env import SAMPLE_DT_S, SETTLE_S, BudgetExhausted, EvalEnv
from eval.runner import run_episode, run_suite, summarize
from eval.tasks import TASKS
from sim_assets.objects import TABLE_TOP_Z


pytestmark = pytest.mark.mujoco


def teleport(env, object_id, xy, yaw_rad):
    """Test-only: put an object flat on the table at xy, at rest."""
    model, data = env._sim.model, env._sim.data
    body = model.body(f"obj_{object_id}").id
    joint = model.body_jntadr[body]
    qpos, dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    height = 2*env._truth.half[object_id][2]
    data.qpos[qpos:qpos + 3] = [xy[0], xy[1], TABLE_TOP_Z + height/2 + .0005]
    data.qpos[qpos + 3:qpos + 7] = [np.cos(yaw_rad/2), 0, 0, np.sin(yaw_rad/2)]
    data.qvel[dof:dof + 6] = 0
    mj.mj_forward(model, data)


@pytest.mark.parametrize("name", list(TASKS))
def test_null_policy_scores_zero(name):
    with EvalEnv(name, 0) as env:
        result = env.run(null)
    assert result["score"] == 0 and result["stages"]["1"] is False
    assert result["error"] is None and result["declared_target"] is None
    assert result["sim_time_s"] == pytest.approx(TASKS[name].budget_s)
    assert result["details"]["moved_mm"] < 1.
    assert all(mm < 1. for mm in result["details"]["final"]["others_moved_mm"].values())


@pytest.mark.parametrize("name", ["place_block", "unstack_book"])
def test_teleporting_the_target_into_the_zone_satisfies_the_strict_goal(name):
    def teleported(task):
        with EvalEnv(task, 4) as env:
            env.declare_target(env.goal["target"])
            region, target = env.goal["region"], env.goal["target"]
            size, half = env._truth.half[target], region["half_size_m"]
            # Lay the object's long side along the zone's long side.
            turn = np.pi/2 if (size[0] > size[1]) != (half[0] > half[1]) else 0.
            teleport(env, target, region["center_m"], region["yaw_rad"] + turn)
            env.station.tick(.5)
            return env.finish()
    full = teleported(name)
    assert full["stages"]["6"] is True and full["stages"]["7"] is True, full["details"]
    assert full["details"]["strict"]["corners_inside"] == 8
    # Approach, contact and the move itself never happened, so the unbroken ladder stops at 1.
    assert full["stages"]["2"] is False and full["score"] == 1
    goal_only = teleported(dataclasses.replace(TASKS[name], required_stages=(1, 6, 7)))
    assert goal_only["score"] == 7


def test_same_seed_is_bitwise_identical():
    def episode(seed):
        with EvalEnv("push_block", seed) as env:
            result = env.run(velocity_scripted)
            return result, np.array(env._sim.data.qpos)
    first, q1 = episode(5)
    second, q2 = episode(5)
    assert first["qpos_hash"] == second["qpos_hash"]
    assert q1.tobytes() == q2.tobytes()
    strip = lambda r: {k: v for k, v in r.items() if k != "wall_s"}
    assert strip(first) == strip(second)
    other, _ = episode(6)
    assert other["qpos_hash"] != first["qpos_hash"]


def test_trace_samples_on_a_fixed_sim_time_grid_and_enforces_the_budget():
    with EvalEnv("touch_block", 1, budget_s=1.) as env:
        start = env.station.trace[0]["t"]
        for dt in (.013, .007, .1, .33):
            env.station.tick(dt)
        with pytest.raises(BudgetExhausted):
            env.station.tick(2.)
        assert env.station.elapsed_s == pytest.approx(1.)
        times = np.array([s["t"] for s in env.station.trace]) - start
        assert np.allclose(np.diff(times), SAMPLE_DT_S, atol=1e-9)
        assert len(times) == 51
        result = env.finish()
    assert result["samples"] == 51 + round(SETTLE_S/SAMPLE_DT_S)
    assert result["sim_time_s"] == pytest.approx(1.)


def test_the_actor_sees_noisy_labelled_perception_only():
    with EvalEnv("place_block", 2) as env:
        snapshot = env.perception.snapshot()
        assert snapshot["source"] == "sim-oracle"
        true_center = 1000*np.array(env.station.trace[0]["objects"][env.goal["target"]]["pos"])
        seen = next(o for o in snapshot["objects"] if o["id"] == env.goal["target"])
        assert 0 < np.linalg.norm(np.subtract(seen["center_mm"], true_center)) < 30
        assert not hasattr(env.station, "data") and not hasattr(env.station, "model")
        assert env.calls["snapshot"] == 1


def test_a_policy_error_is_recorded_and_scored():
    def broken(env):
        env.declare_target(env.goal["target"])
        env.station.command({"left": {"velocity_mm_s": [100, 0, 0], "grip": "hold"}}, .1)
    with EvalEnv("touch_block", 0) as env:
        result = env.run(broken)
    assert "ValueError" in result["error"] and result["score"] == 1


def test_runner_names_a_log_folder_per_episode_without_creating_it(tmp_path):
    result = run_episode("touch_block", 0, "null", log_root=tmp_path / "episodes")
    assert result["infra_error"] is None
    assert result["log_dir"] == str(tmp_path / "episodes" / "touch_block-0")
    assert not (tmp_path / "episodes").exists()   # created only by a policy that keeps a log


@pytest.mark.slow
def test_runner_spawns_workers_and_summarizes():
    results = run_suite(["touch_block"], [0, 1], "null", jobs=2)
    assert [r["seed"] for r in results] == [0, 1]
    assert all(r["infra_error"] is None and r["score"] == 0 for r in results)
    summary = summarize(results)
    assert summary["touch_block"]["reached"][1] == dict(k=0, n=2, rate=0., ci95=pytest.approx([0., .658], abs=1e-3))


def test_the_result_reports_the_budget_actually_used():
    with EvalEnv("touch_block", 0, budget_s=7.) as env:
        assert env.run(null)["budget_s"] == 7.
