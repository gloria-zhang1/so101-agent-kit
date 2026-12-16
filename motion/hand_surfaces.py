"""Named contact surfaces on an SO-101 hand, measured from the model's collision geometry.

A hand is more than its fingertips. Each finger is a thin plate: its two broad
outer faces (the backs of the jaws) are flat and wide, while its edges and tips
are rounded. Skills can press, push or brace with any listed surface, and the
self-model can describe them to the planner.

Surfaces are expressed in the gripper body's frame, which moves with the fixed
jaw. The moving jaw's back moves with the jaw, so it is listed but not used as
a rigid tool face.
"""

from dataclasses import dataclass
import itertools

import mujoco as mj
import numpy as np

from motion.arm_index import ArmIndex


@dataclass(frozen=True)
class Surface:
    name: str
    shape: str            # "flat" or "rounded"
    center_local: tuple   # metres, gripper body frame
    normal_local: tuple   # unit vector, gripper body frame, pointing out of the hand
    size_mm: tuple        # extent across the face: (along the fingers, across the fingers)
    rigid: bool           # False when the surface moves with the jaw
    notes: str
    body: str = "gripper" # "gripper" (moves with the fixed jaw) or "moving_jaw"

    def body_id(self, arm):
        return arm.gripper_body if self.body == "gripper" else arm.moving_jaw_body

    def world(self, data, arm):
        """(centre, outward normal) in the station frame."""
        body = self.body_id(arm)
        rot = data.xmat[body].reshape(3, 3)
        center = data.xpos[body] + rot @ np.asarray(self.center_local)
        return center, rot @ np.asarray(self.normal_local)

    def describe(self):
        return dict(name=self.name, shape=self.shape, size_mm=[round(v, 1) for v in self.size_mm],
                    rigid=self.rigid, notes=self.notes)


def _quat_mat(quat):
    mat = np.zeros(9)
    mj.mju_quat2Mat(mat, np.asarray(quat, dtype=float))
    return mat.reshape(3, 3)


def _plates(model, body_id):
    """Thin collision boxes (finger plates) on a body, as (corners, thin axis) in the body frame."""
    plates = []
    for geom in np.flatnonzero(model.geom_bodyid == body_id):
        if int(model.geom_type[geom]) != int(mj.mjtGeom.mjGEOM_BOX) or not model.geom_contype[geom]:
            continue
        size = model.geom_size[geom]
        if size.min() > .0015:
            continue
        rot = _quat_mat(model.geom_quat[geom])
        corners = np.array([model.geom_pos[geom] + rot @ (np.array(s) * size)
                            for s in itertools.product((-1, 1), repeat=3)])
        plates.append((corners, rot[:, int(np.argmin(size))]))
    return plates


def _local_point(model, data, body_id, world_point):
    rot = data.xmat[body_id].reshape(3, 3)
    return rot.T @ (world_point - data.xpos[body_id])


def hand_surfaces(model, hand):
    """The hand's named contact surfaces, keyed by name."""
    arm = ArmIndex(model, hand)
    data = mj.MjData(model)
    mj.mj_kinematics(model, data)
    fixed_tip, moving_tip = arm.tip_geoms
    tool_axis = np.array([0., 0., -1.])   # tool forward is -z of the gripper body
    toward_moving = _local_point(model, data, arm.gripper_body, data.geom_xpos[moving_tip]) \
        - _local_point(model, data, arm.gripper_body, data.geom_xpos[fixed_tip])
    surfaces = {}

    plates = _plates(model, arm.gripper_body)
    if plates:
        corners = np.vstack([c for c, _ in plates])
        normal = plates[int(np.argmax([np.ptp(c, axis=0).max() for c, _ in plates]))][1]
        if np.dot(normal, toward_moving) > 0:
            normal = -normal   # the back of the fixed jaw faces away from the moving jaw
        normal = normal / np.linalg.norm(normal)
        across = np.cross(normal, tool_axis)
        across /= np.linalg.norm(across)
        along_values = corners @ tool_axis
        across_values = corners @ across
        face = float(np.max(corners @ normal))
        center = (normal * face + tool_axis * (along_values.min() + along_values.max()) / 2
                  + across * (across_values.min() + across_values.max()) / 2)
        surfaces["fixed_jaw_back"] = Surface(
            "fixed_jaw_back", "flat", tuple(center), tuple(normal),
            (1000 * float(np.ptp(along_values)), 1000 * float(np.ptp(across_values))), True,
            "Flat outer back of the fixed jaw. Rigid. Use it as a paddle to push, as a palm to press down "
            "or brace, or as a wall to hold something against. Near the wrist the jaw thickens and sticks out "
            "past this face, so to press with it, tilt the hand until the fingertip end is lowest.")
        tip_local = _local_point(model, data, arm.gripper_body, data.geom_xpos[fixed_tip])
        surfaces["fixed_jaw_back_low"] = Surface(
            "fixed_jaw_back_low", "flat",
            tuple(normal * face + tool_axis * (float(np.dot(tip_local, tool_axis)) - .012)
                  + across * float(np.dot(center, across))),
            tuple(normal), (24., 1000 * float(np.ptp(across_values))), True,
            "The part of the fixed jaw's back nearest the fingertip, for low pushes on thin objects.")

    moving = _plates(model, arm.moving_jaw_body)
    if moving:
        corners = np.vstack([c for c, _ in moving])
        normal_m = moving[int(np.argmax([np.ptp(c, axis=0).max() for c, _ in moving]))][1]
        # In the moving jaw's frame, point away from the fixed fingertip.
        fixed_in_moving = _local_point(model, data, arm.moving_jaw_body, data.geom_xpos[fixed_tip])
        if np.dot(normal_m, fixed_in_moving - corners.mean(axis=0)) > 0:
            normal_m = -normal_m
        normal_m = normal_m / np.linalg.norm(normal_m)
        face_m = float(np.max(corners @ normal_m))
        inplane = corners - np.outer(corners @ normal_m, normal_m)
        extent = np.ptp(inplane, axis=0)
        surfaces["moving_jaw_back"] = Surface(
            "moving_jaw_back", "flat", tuple(inplane.mean(axis=0) + normal_m * face_m), tuple(normal_m),
            tuple(sorted((1000 * extent).tolist(), reverse=True)[:2]), False,
            "Flat outer back of the moving jaw. Smaller, and it moves when the jaw opens or closes, "
            "so it is a weaker tool face than the fixed jaw's back.", body="moving_jaw")

    tips_local = (_local_point(model, data, arm.gripper_body, data.geom_xpos[fixed_tip])
                  + _local_point(model, data, arm.gripper_body, data.geom_xpos[moving_tip])) / 2
    surfaces["fingertips"] = Surface(
        "fingertips", "rounded", tuple(tips_local), tuple(tool_axis), (2 * 1000 * model.geom_size[fixed_tip, 0], 8.),
        True, "Rounded finger ends (position shown with the jaw at its zero angle). Precise pinching and "
              "poking; can slide over thin edges when pushing.")
    surfaces["finger_edges"] = Surface(
        "finger_edges", "rounded", tuple(tips_local), tuple(np.cross(tool_axis, toward_moving / np.linalg.norm(toward_moving))),
        (55., 2.), True, "Thin rounded sides of the fingers. Not a good pushing face.")
    return surfaces


def describe_surfaces(model, hand):
    """JSON-ready list for the embodiment card."""
    return [s.describe() for s in hand_surfaces(model, hand).values()]
