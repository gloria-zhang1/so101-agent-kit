"""A robot-only view of the station for skills: control surface plus proprioception.

Skills need the arm's own geometry (fingertip positions, wrist angles, the
Jacobian) but must never read where objects are. When the station is a traced
evaluation station, it offers only command, tick, stop, diagnostics and
observe. ProprioSim forwards those and keeps a kinematic copy of the two arms
in a model with nothing else on the table, updated from the joint readings
after every tick. Object positions come only from perception.
"""

import math

import mujoco as mj
import numpy as np

from harness.contracts import HANDS
from sim_assets.objects import TABLE_TOP_Z, SceneSpec
from sim_assets.mujoco_station import JOINTS


class ProprioSim:
    """Looks like LiveSim to skills, but its `data` holds only the arms' own joint state."""

    def __init__(self, station, *, table_z_m=TABLE_TOP_Z):
        self.station = station
        self.model, _ = SceneSpec("robot only").build()
        self.data = mj.MjData(self.model)
        self.scene_metadata = {"scene": "robot only", "table_z_m": table_z_m}
        self._qpos = {hand: self.model.jnt_qposadr[[self.model.joint(f"{hand}_{j}").id for j in JOINTS]]
                      for hand in HANDS}
        self._jaw_range = {hand: self.model.jnt_range[self.model.joint(f"{hand}_gripper").id] for hand in HANDS}
        self.sync()

    def sync(self, diagnostics=None):
        """Copy the measured joint angles into the robot-only model and update its kinematics."""
        diagnostics = diagnostics or self.station.diagnostics()
        for hand in HANDS:
            joints = diagnostics["joints"][hand]
            angles = [math.radians(joints[j]) for j in JOINTS[:5]]
            low, high = self._jaw_range[hand]
            angles.append(low + joints["gripper"] / 100. * (high - low))
            self.data.qpos[self._qpos[hand]] = angles
        self.data.time = float(diagnostics["sim_time_s"])
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        return diagnostics

    # The control surface skills use, forwarded to the real station.
    def command(self, commands, horizon_s):
        self.station.command(commands, horizon_s)

    def tick(self, dt_s):
        try:
            self.station.tick(dt_s)
        finally:
            self.sync()

    def stop(self):
        self.station.stop()

    def diagnostics(self):
        return self.sync()

    def observe(self):
        return self.station.observe()


def check_kinematic_copy(proprio, sim, tolerance_mm=2.):
    """Test helper: the copy's tool sites match the real simulator's within tolerance."""
    errors = {}
    for hand in HANDS:
        site = proprio.model.site(f"{hand}_gripperframe").id
        real = np.asarray(sim.diagnostics()["tool_xyz_m"][hand])
        errors[hand] = 1000 * float(np.linalg.norm(proprio.data.site_xpos[site] - real))
    return all(e <= tolerance_mm for e in errors.values()), errors
