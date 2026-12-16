"""The eval bench's realism presets: nominal is the ideal simulator; stress departs from it.

A stressed episode draws, from its own seed stream, a perception calibration
offset the station does not know about, extra perception noise, and scales on
friction, mass and motor strength. Nominal episodes must stay bit-for-bit what
they were, so earlier results remain comparable.
"""

import mujoco as mj
import numpy as np
import pytest

from eval.env import REALISM, EvalEnv
from eval.runner import run_episode
from motion.arm_index import ArmIndex


pytestmark = pytest.mark.mujoco


def test_nominal_departs_from_nothing():
    env = EvalEnv("touch_block", 0)
    assert env.realism_drawn == dict(name="nominal", calibration_mm=[0., 0., 0.], friction=1., mass=1., motor=1.)
    assert env.perception.snapshot()["objects"][0]["uncertainty_mm"] == 3.


def test_stress_draws_are_repeatable_per_seed_and_vary_across_seeds():
    a, b, c = (EvalEnv("touch_block", s, realism="stress") for s in (4, 4, 5))
    assert a.realism_drawn == b.realism_drawn != c.realism_drawn
    stress = REALISM["stress"]
    drawn = a.realism_drawn
    assert all(abs(v) <= stress.calibration_mm for v in drawn["calibration_mm"])
    assert stress.friction[0] <= drawn["friction"] <= stress.friction[1]
    assert stress.motor[0] <= drawn["motor"] <= stress.motor[1]


def test_stress_changes_the_physics_it_names():
    plain, hard = EvalEnv("place_block", 2), EvalEnv("place_block", 2, realism="stress")
    k = hard.realism_drawn
    for hand in ("left", "right"):
        for actuator in ArmIndex(hard._sim.model, hand).actuators:
            assert hard._sim.model.actuator_gainprm[actuator, 0] == pytest.approx(
                plain._sim.model.actuator_gainprm[actuator, 0] * k["motor"])
            assert hard._sim.model.actuator_forcerange[actuator, 1] == pytest.approx(
                plain._sim.model.actuator_forcerange[actuator, 1] * k["motor"])
    table = hard._sim.model.geom("table").id
    assert hard._sim.model.geom_friction[table, 0] == pytest.approx(plain._sim.model.geom_friction[table, 0] * k["friction"])
    body = hard._sim.model.body(f"obj_{hard.goal['target']}").id
    assert hard._sim.model.body_mass[body] == pytest.approx(plain._sim.model.body_mass[body] * k["mass"])


def test_stressed_perception_carries_a_hidden_calibration_offset():
    env = EvalEnv("place_block", 2, realism="stress")
    target = env.goal["target"]
    truth = 1000 * env._sim.data.body(f"obj_{target}").xpos
    seen = np.array([env.perception.track(target)["center_mm"] for _ in range(300)])
    offset = seen.mean(axis=0) - truth
    assert np.allclose(offset, env.realism_drawn["calibration_mm"], atol=2.)
    assert env.perception.track(target)["uncertainty_mm"] == REALISM["stress"].pos_sigma_mm   # the bias is not reported


def test_the_result_records_what_was_drawn():
    result = run_episode("touch_block", 1, "null", realism="stress")
    assert result["infra_error"] is None and result["realism"]["name"] == "stress"


def test_heavier_objects_stay_numerically_stable():
    # Seed 9 draws 1.45x object mass; without recomputing MuJoCo's mass-derived constants
    # its contacts blew up and MuJoCo silently reset the scene mid-episode.
    from eval.baselines import skills_scripted
    with EvalEnv("place_block", 9, realism="stress") as env:
        assert env.realism_drawn["mass"] > 1.4
        env.run(skills_scripted)
        warnings = env._sim.data.warning
        assert all(warnings[w].number == 0 for w in (mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL,
                                                       mj.mjtWarning.mjWARN_BADQACC))
