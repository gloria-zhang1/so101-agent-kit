"""One evaluation episode: a sampled scene in LiveSim, oracle perception, a traced station.

The actor gets:
- env.instruction            the task in words (objects named by label)
- env.perception             noisy oracle perception (snapshot, track)
- env.station                LiveSim's control surface (command, tick, stop, diagnostics)
- env.rng                    its own random stream
- env.declare_target(id)     the object it has chosen to act on (scored by stage 1)
- env.count_model_call()     for policies that call a model, so the summary can report it

The actor must not touch env._sim or env._truth: those are the simulator and
the grader's independent view of it. Physics advances only when the actor
calls station.tick; nothing sleeps on the wall clock.
"""

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time
import traceback

import mujoco as mj
import numpy as np

from eval.ladder import score
from harness.contracts import HANDS
from eval.tasks import TASKS
from eval.truth import TruthReader
from motion.arm_index import ArmIndex
from sim_assets.live_sim import LiveSim
from perception.oracle import OraclePerception


SAMPLE_DT_S = .02
SETTLE_S = 1.


@dataclass(frozen=True)
class Realism:
    """How far an episode's station departs from the ideal simulator, sampled once per episode.

    Perception: noise, a fixed size error and a calibration offset it does not know about
    (up to calibration_mm in x and y, half that in z). Physics: scales on the sliding
    friction of objects and table, on object mass, and on arm and gripper motor stiffness
    and torque limit. The skills keep their nominal model of the arm, so a stressed
    episode also tests how they cope with a mismatch between model and hardware.
    """
    name: str
    pos_sigma_mm: float = 3.
    yaw_sigma_deg: float = 3.
    size_bias: float = .05
    calibration_mm: float = 0.
    friction: tuple = (1., 1.)
    mass: tuple = (1., 1.)
    motor: tuple = (1., 1.)


REALISM = {
    "nominal": Realism("nominal"),
    "stress": Realism("stress", pos_sigma_mm=8., yaw_sigma_deg=6., size_bias=.10, calibration_mm=6.,
                      friction=(.6, 1.4), mass=(.7, 1.5), motor=(.6, 1.)),
}


def _apply_realism(sim, realism, rng):
    """Sample this episode's departures and apply the physical ones to the simulator's model."""
    uniform = lambda pair: float(rng.uniform(*pair)) if pair[0] != pair[1] else float(pair[0])
    calibration = (rng.uniform(-1, 1, 3) * realism.calibration_mm * np.array([1., 1., .5])
                   if realism.calibration_mm else np.zeros(3))
    drawn = dict(name=realism.name, calibration_mm=[round(float(v), 2) for v in calibration],
                 friction=round(uniform(realism.friction), 3), mass=round(uniform(realism.mass), 3),
                 motor=round(uniform(realism.motor), 3))
    model = sim.model
    bodies = {model.body(info["body"]).id for info in sim.scene_metadata["objects"].values()}
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] in bodies or geom == model.geom("table").id:
            model.geom_friction[geom, 0] *= drawn["friction"]
    for body in bodies:
        model.body_mass[body] *= drawn["mass"]
        model.body_inertia[body] *= drawn["mass"]
    for hand in HANDS:
        for actuator in ArmIndex(model, hand).actuators:
            model.actuator_gainprm[actuator, 0] *= drawn["motor"]
            model.actuator_biasprm[actuator, 1] *= drawn["motor"]
            model.actuator_forcerange[actuator] *= drawn["motor"]
    if drawn["mass"] != 1.:
        # Contact softness is scaled by constants MuJoCo derives from masses when it builds the
        # model; recompute them (on scratch data, leaving the scene as it is) or contacts go unstable.
        mj.mj_setConst(model, mj.MjData(model))
    return drawn


class BudgetExhausted(Exception):
    """The episode's simulated-time budget has run out."""


class CountingPerception:
    """Perception with call counts, so the summary can report how often the actor looked."""

    def __init__(self, perception, calls):
        self._perception = perception
        self._calls = calls
        self.source = perception.source

    def snapshot(self):
        self._calls["snapshot"] += 1
        return self._perception.snapshot()

    def track(self, object_id):
        self._calls["track"] += 1
        return self._perception.track(object_id)


class TracedStation:
    """LiveSim's control surface that records a truth sample every `sample_dt` of sim time.

    Ticks are split on the sampling grid, so the trace has one sample per grid
    point however the actor chooses its tick lengths. A tick past the budget
    advances to the budget and raises BudgetExhausted.
    """

    def __init__(self, sim, truth, *, budget_s, sample_dt=SAMPLE_DT_S, calls=None):
        self._sim, self._truth = sim, truth
        self._step_s = float(sim.model.opt.timestep)
        self._every = max(1, round(sample_dt/self._step_s))
        self._budget_steps = round(budget_s/self._step_s)
        self._steps = 0
        self._carry = 0.
        self._limited = True
        self.calls = calls if calls is not None else Counter()
        self.trace = [truth.sample()]

    # The actor's interface, mirroring LiveSim.
    def command(self, commands, horizon_s):
        self.calls["command"] += 1
        self._sim.command(commands, horizon_s)

    def stop(self):
        self.calls["stop"] += 1
        self._sim.stop()

    def diagnostics(self):
        self.calls["diagnostics"] += 1
        return self._sim.diagnostics()

    def observe(self):
        self.calls["observe"] += 1
        return self._sim.observe()

    def tick(self, dt_s):
        if not (type(dt_s) in (int, float) and math.isfinite(dt_s) and 0 <= dt_s <= 6):
            raise ValueError("A tick duration must be finite and between 0 and 6 seconds.")
        self.calls["tick"] += 1
        self._advance(dt_s)

    def _advance(self, dt_s):
        self._carry += dt_s
        steps = int((self._carry + 1e-12)/self._step_s)
        self._carry = max(0., self._carry - steps*self._step_s)
        exhausted = False
        if self._limited and steps > self._budget_steps - self._steps:
            steps, exhausted = max(0, self._budget_steps - self._steps), True
        while steps:
            chunk = min(steps, self._every - self._steps % self._every)
            self._sim.tick(chunk*self._step_s)
            self._steps += chunk
            steps -= chunk
            if self._steps % self._every == 0:
                self.trace.append(self._truth.sample())
        if exhausted:
            raise BudgetExhausted(f"The {self._budget_steps*self._step_s:g} s simulated-time budget is used up.")

    # Episode bookkeeping, not for the actor.
    @property
    def elapsed_s(self):
        return self._steps*self._step_s

    @property
    def remaining_s(self):
        return max(0., (self._budget_steps - self._steps)*self._step_s)

    def _settle(self, seconds):
        self._limited = False
        self._sim.stop()
        self._advance(seconds)


def qpos_hash(data):
    return hashlib.sha256(np.ascontiguousarray(data.qpos).tobytes()).hexdigest()[:16]


class EvalEnv:
    """A task sampled for one seed: scene, perception noise and policy streams all derive from it."""

    def __init__(self, task, seed, *, budget_s=None, sample_dt=SAMPLE_DT_S, log_dir=None, realism="nominal"):
        self.task = TASKS[task] if isinstance(task, str) else task
        self.seed = int(seed)
        # Child streams are fixed by index, so adding the realism stream leaves the others unchanged.
        scene_seq, perception_seq, policy_seq, realism_seq = np.random.SeedSequence(self.seed).spawn(4)
        self.scene, self.instruction, self.goal = self.task.sample(np.random.default_rng(scene_seq))
        self._sim = LiveSim(scene=self.scene)
        self.realism = REALISM[realism] if isinstance(realism, str) else realism
        self.realism_drawn = _apply_realism(self._sim, self.realism, np.random.default_rng(realism_seq))
        self._truth = TruthReader(self._sim.model, self._sim.data, self._sim.scene_metadata)
        self.calls = Counter()
        self.perception = CountingPerception(
            OraclePerception(self._sim, rng=np.random.default_rng(perception_seq),
                             pos_sigma_mm=self.realism.pos_sigma_mm, yaw_sigma_deg=self.realism.yaw_sigma_deg,
                             size_bias=self.realism.size_bias, bias_mm=self.realism_drawn["calibration_mm"]),
            self.calls)
        self.rng = np.random.default_rng(policy_seq)
        self.budget_s = float(budget_s or self.task.budget_s)
        self.station = TracedStation(self._sim, self._truth, budget_s=self.budget_s,
                                     sample_dt=sample_dt, calls=self.calls)
        self.declarations = []
        # Where a policy may keep its own episode log (the runner gives each episode one).
        # The folder need not exist; the grader never reads it.
        self.log_dir = None if log_dir is None else Path(log_dir)
        self._result = None

    def declare_target(self, object_id):
        """Record which object the actor has chosen to act on. The last declaration counts."""
        self.declarations.append(dict(t=round(self.station.elapsed_s, 3), object_id=str(object_id)))

    @property
    def declared_target(self):
        return self.declarations[-1]["object_id"] if self.declarations else None

    def count_model_call(self, n=1):
        self.calls["model"] += int(n)

    def run(self, policy):
        """Run `policy(env)` (a callable, or a module with run(env)) and score the episode."""
        act = policy if callable(policy) else policy.run
        started = time.perf_counter()
        error = None
        try:
            act(self)
        except BudgetExhausted:
            pass
        except Exception as exc:  # A policy bug is part of the result, not a crash of the bench.
            error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        return self.finish(error=error, wall_s=time.perf_counter() - started)

    def finish(self, *, error=None, wall_s=None):
        """Stop the hands, let the scene settle, and score the trace."""
        if self._result is not None:
            return self._result
        policy_s = self.station.elapsed_s
        self.station._settle(SETTLE_S)
        ladder = score(self.station.trace, self.goal, self.task.required_stages, self.declared_target)
        self._result = dict(
            task=self.task.name, seed=self.seed, instruction=self.instruction, goal=self.goal,
            required_stages=list(self.task.required_stages), declared_target=self.declared_target,
            stages={str(s): v for s, v in ladder["stages"].items()}, score=ladder["score"],
            details=ladder["details"], sim_time_s=round(policy_s, 3), budget_s=self.budget_s,
            wall_s=None if wall_s is None else round(wall_s, 3), calls=dict(sorted(self.calls.items())),
            samples=len(self.station.trace), qpos_hash=qpos_hash(self._sim.data), error=error,
            log_dir=None if self.log_dir is None else str(self.log_dir), realism=dict(self.realism_drawn),
        )
        return self._result

    def close(self):
        self._sim.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
