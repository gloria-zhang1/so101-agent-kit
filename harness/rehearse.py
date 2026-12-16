"""Rehearsal: try skill calls in a disposable twin built from what the robot perceives.

The twin is rebuilt for every rehearsal from the current perception snapshot
(object ids, labels, sizes and poses, with their measurement error) and the
arms' current joint angles. It never copies the real simulator's state: on the
real arms there is no such state to copy, and a twin built from perception is
also what a real deployment would have. Mass and friction are assumed, so a
rehearsal predicts geometry (reach, collisions, what blocks what) better than
fine contact. Its results are predictions, never evidence of task completion.
"""

from contextlib import contextmanager
import math

import numpy as np

from harness.contracts import HANDS
from harness.proprio import ProprioSim
from sim_assets.live_sim import LiveSim
from perception.oracle import OraclePerception
from sim_assets.objects import BoxSpec, RegionSpec, SceneSpec
from skills.context import SkillContext


def scene_from_perception(snapshot, joint_q):
    """A SceneSpec of perceived boxes and regions, with the arms at `joint_q` ({hand: 6 radians})."""
    objects = []
    for obj in snapshot["objects"]:
        objects.append(BoxSpec(obj["id"], obj["label"], tuple(v / 1000 for v in obj["size_mm"]),
                               tuple(v / 1000 for v in obj["center_mm"]), yaw_rad=math.radians(obj["yaw_deg"])))
    regions = [RegionSpec(r["id"], r["label"], tuple(v / 1000 for v in r["center_mm"][:2]),
                          tuple(v / 1000 for v in r["half_size_mm"]), yaw_rad=math.radians(r["yaw_deg"]))
               for r in snapshot["regions"]]
    return SceneSpec("rehearsal twin", objects=tuple(objects), regions=tuple(regions),
                     initial_q_rad={hand: list(q) for hand, q in joint_q.items()})


def twin_factory(station):
    """A callable for run_episode(twin=...): each call yields a SkillContext bound to a fresh twin."""

    @contextmanager
    def twin():
        proprio = station.proprio
        proprio.sync()
        joint_q = {hand: proprio.data.qpos[proprio._qpos[hand]].copy() for hand in HANDS}
        sim = LiveSim(scene=scene_from_perception(station.perception.snapshot(), joint_q))
        try:
            # Inside the twin the perceived scene is the truth, so its perception is exact.
            perception = OraclePerception(sim, rng=np.random.default_rng(0), pos_sigma_mm=0., yaw_sigma_deg=0.,
                                          size_bias=0.)
            # A held object is not carried over: the twin starts with empty hands.
            yield SkillContext(ProprioSim(sim), perception)
        finally:
            sim.close()

    return twin
