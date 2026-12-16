"""The robot-only adapter that lets skills run inside the eval bench without seeing objects."""

import pytest

from eval.env import EvalEnv
from harness.proprio import ProprioSim, check_kinematic_copy
from skills import manipulation as m
from skills.context import SkillContext


pytestmark = pytest.mark.mujoco


def test_kinematic_copy_tracks_the_real_arms_and_holds_no_objects():
    env = EvalEnv("place_block", 3)
    sim = ProprioSim(env.station)
    ok, errors = check_kinematic_copy(sim, env._sim)
    assert ok, errors
    # The robot-only model has no free bodies: object poses cannot leak through it.
    assert sim.model.nq == 12 and "objects" not in sim.scene_metadata
    ctx = SkillContext(sim, env.perception)
    hand = "right"
    result = m.turn_wrist(ctx, hand, 30)
    assert result["ok"], result
    ok, errors = check_kinematic_copy(sim, env._sim)
    assert ok, errors
    assert sim.data.time == pytest.approx(env._sim.data.time)


@pytest.mark.slow
def test_scripted_skills_baseline_runs_an_episode_through_the_traced_station():
    from eval.baselines import skills_scripted
    env = EvalEnv("touch_block", 3)
    result = env.run(skills_scripted)
    assert result["error"] is None, result["error"]
    assert result["score"] >= 3
