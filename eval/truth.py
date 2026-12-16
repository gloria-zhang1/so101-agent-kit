"""Ground truth for the grader, read straight from MjData.

This is the only place in the bench that reads simulator state for scoring.
It shares nothing with the actor's perception (perception.oracle): no noise, no
size bias, its own contact thresholds. A sample is a plain dict:

    {"t": sim time s,
     "objects": {object_id: {
         "pos": [x, y, z] m, "quat": [w, x, y, z], "size": [sx, sy, sz] m (full lengths),
         "aabb_min": [x, y, z] m, "aabb_max": [x, y, z] m, "lowest_z": m,
         "tilt_deg": angle between the box's own +Z and world +Z,
         "speed": linear m/s, "spin": angular rad/s,
         "force": {hand: summed arm-object normal force in N},
         "jaw_force": {hand: {"fixed": N, "moving": N}},
         "touching": sorted names of what touches it: "table", "world", a hand, or another object id}},
     "tips": {hand: [x, y, z] m, fingertip midpoint},
     "surface_mm": {hand: {object_id: distance from the fingertip midpoint to the box surface}}}
"""

import math

import mujoco as mj
import numpy as np

from harness.contracts import HANDS
from motion.arm_index import ArmIndex


# A contact counts toward `touching` only if its normal force exceeds this.
TOUCH_N = 1e-3


def surface_distance(point, center, rot, half):
    """Distance (m) from a point to the surface of a solid box; 0 inside it."""
    local = rot.T @ (np.asarray(point) - center)
    outside = np.maximum(np.abs(local) - half, 0.)
    return float(np.linalg.norm(outside))


class TruthReader:
    """Samples objects, contacts and fingertips from one LiveSim's model and data."""

    def __init__(self, model, data, scene_metadata):
        self.model, self.data = model, data
        self.arms = {hand: ArmIndex(model, hand) for hand in HANDS}
        self.bodies, self.half, self.dofs = {}, {}, {}
        for object_id, info in sorted(scene_metadata["objects"].items()):
            body = model.body(info["body"]).id
            self.bodies[object_id] = body
            self.half[object_id] = np.array(info["size_m"], float)/2
            self.dofs[object_id] = int(model.jnt_dofadr[model.body_jntadr[body]])
        self._body_to_id = {b: i for i, b in self.bodies.items()}
        self._table = model.geom("table").id
        self._jaws = {hand: {arm.gripper_body: "fixed", arm.moving_jaw_body: "moving"}
                      for hand, arm in self.arms.items()}
        self._force = np.zeros(6)

    def _owner(self, body):
        for hand, arm in self.arms.items():
            if arm.owns_body(body):
                return hand
        return None

    def _touching(self):
        touching = {i: set() for i in self.bodies}
        model, data = self.model, self.data
        for index, contact in enumerate(data.contact):
            if contact.dist > 0 or contact.efc_address < 0:
                continue
            mj.mj_contactForce(model, data, index, self._force)
            if abs(self._force[0]) <= TOUCH_N:
                continue
            geoms = contact.geom
            bodies = [model.geom_bodyid[g] for g in geoms]
            for mine, other, other_geom in ((bodies[0], bodies[1], geoms[1]), (bodies[1], bodies[0], geoms[0])):
                object_id = self._body_to_id.get(mine)
                if object_id is None:
                    continue
                if other_geom == self._table:
                    name = "table"
                elif other in self._body_to_id:
                    name = self._body_to_id[other]
                else:
                    name = self._owner(other) or "world"
                touching[object_id].add(name)
        return touching

    def sample(self):
        data = self.data
        touching = self._touching()
        tips = {hand: arm.tip_mid(data) for hand, arm in self.arms.items()}
        objects, surface = {}, {hand: {} for hand in HANDS}
        for object_id, body in self.bodies.items():
            pos = data.xpos[body].copy()
            rot = data.xmat[body].reshape(3, 3)
            half = self.half[object_id]
            extent = np.abs(rot) @ half
            dof = self.dofs[object_id]
            force, jaw_force = {}, {}
            for hand, arm in self.arms.items():
                found = arm.body_contacts(data, body)
                force[hand] = round(sum(f for _, f in found), 6)
                jaws = {"fixed": 0., "moving": 0.}
                for arm_body, f in found:
                    jaw = self._jaws[hand].get(arm_body)
                    if jaw is not None:
                        jaws[jaw] += f
                jaw_force[hand] = {k: round(v, 6) for k, v in jaws.items()}
                surface[hand][object_id] = round(1000*surface_distance(tips[hand], pos, rot, half), 3)
            objects[object_id] = {
                "pos": pos.tolist(),
                "quat": data.xquat[body].tolist(),
                "size": (2*half).tolist(),
                "aabb_min": (pos - extent).tolist(),
                "aabb_max": (pos + extent).tolist(),
                "lowest_z": float(pos[2] - extent[2]),
                "tilt_deg": math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1)))),
                "speed": float(np.linalg.norm(data.qvel[dof:dof+3])),
                "spin": float(np.linalg.norm(data.qvel[dof+3:dof+6])),
                "force": force,
                "jaw_force": jaw_force,
                "touching": sorted(touching[object_id]),
            }
        return {"t": round(float(data.time), 6), "objects": objects,
                "tips": {hand: tip.tolist() for hand, tip in tips.items()}, "surface_mm": surface}
