"""Model indices and measurements for one SO-101 arm, independent of any task."""

import mujoco as mj
import numpy as np

from harness.contracts import check_hand
from sim_assets.mujoco_station import JOINTS


class ArmIndex:
    """Joint, actuator, site and body ids for `hand` in a two-arm station model."""

    def __init__(self, model, hand):
        check_hand(hand)
        self.model, self.hand = model, hand
        names = [f"{hand}_{joint}" for joint in JOINTS]
        self.joint_names = tuple(names)
        self.joints = np.array([model.joint(name).id for name in names])
        self.actuators = np.array([model.actuator(name).id for name in names])
        self.qpos = model.jnt_qposadr[self.joints]
        self.dofs = model.jnt_dofadr[self.joints]
        self.arm_dofs = self.dofs[:5]
        self.limits = model.jnt_range[self.joints].copy()
        self.site = model.site(f"{hand}_gripperframe").id
        self.tip_geoms = tuple(model.geom(f"{hand}_{jaw}_jaw_sph_tip1").id for jaw in ("fixed", "moving"))
        self.root_body = model.body(f"{hand}_base").id
        self.gripper_body = model.body(f"{hand}_gripper").id
        self.moving_jaw_body = model.body(f"{hand}_moving_jaw_so101_v1").id

    def owns_body(self, body_id):
        return self.model.body_rootid[body_id] == self.model.body_rootid[self.root_body]

    def joint_q(self, data):
        return data.qpos[self.qpos].copy()

    def site_xyz(self, data):
        """The gripperframe site, in metres in the station frame."""
        return data.site_xpos[self.site].copy()

    def tip_mid(self, data):
        """Midpoint of the two distal fingertip spheres, in metres."""
        fixed, moving = self.tip_geoms
        return (data.geom_xpos[fixed] + data.geom_xpos[moving]) / 2

    def tip_gap(self, data):
        """Distance between the fingertip sphere surfaces, in metres."""
        fixed, moving = self.tip_geoms
        distance = np.linalg.norm(data.geom_xpos[moving] - data.geom_xpos[fixed])
        return max(0., distance - self.model.geom_size[[fixed, moving], 0].sum())

    def tool_forward(self, data):
        """Unit vector pointing out of the gripper, along the fingers."""
        return -data.xmat[self.gripper_body].reshape(3, 3)[:, 2].copy()

    def jaw_gap_limits(self):
        """Fingertip gap (metres) with the jaw at its closed and open joint limits."""
        data = mj.MjData(self.model)
        gaps = []
        for limit in self.limits[5]:
            data.qpos[self.qpos[5]] = limit
            mj.mj_kinematics(self.model, data)
            gaps.append(self.tip_gap(data))
        return min(gaps), max(gaps)

    def tip_gap_at(self, jaw_rad):
        """Fingertip gap (metres) with the jaw joint at `jaw_rad`."""
        data = mj.MjData(self.model)
        data.qpos[self.qpos[5]] = jaw_rad
        mj.mj_kinematics(self.model, data)
        return self.tip_gap(data)

    def body_contacts(self, data, body_id):
        """Contacts between this arm and `body_id`, as (arm body id, normal force in N)."""
        found = []
        force = np.zeros(6)
        for index, contact in enumerate(data.contact):
            if contact.efc_address < 0 or contact.dist > 0:
                continue
            a, b = (self.model.geom_bodyid[g] for g in contact.geom)
            for mine, other in ((a, b), (b, a)):
                if other == body_id and self.owns_body(mine):
                    mj.mj_contactForce(self.model, data, index, force)
                    found.append((int(mine), float(abs(force[0]))))
        return found
