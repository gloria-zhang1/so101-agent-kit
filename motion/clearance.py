"""Predict the space a hand sweeps during a move, and check it against obstacle boxes.

move_to's long moves steer the joints toward the planned posture. That path
curves, can dip close to the table, and knows nothing about objects. Given
postures along a predicted path (motion.servo.predict), this module poses a
scratch copy of the arm and tests the hand's collision shapes, from the forearm
down, as oriented boxes against obstacle boxes: usually the perceived objects, each grown by a margin and its
own measurement uncertainty. A held object can ride along as one more box.

The check guards the sweep, not the ends: an obstacle the hand already
overlaps at the start, or must come close to at the goal, is allowed only in
that opening or closing stretch, and only within 40 mm of fingertip travel.
"""

from dataclasses import dataclass
import math

import mujoco as mj
import numpy as np

from motion.arm_index import ArmIndex


TILTED_DEG = 10.
END_WINDOW_M = .04      # how far the fingertips may travel while still in an allowed end stretch


@dataclass(frozen=True)
class Obstacle:
    """A box in the station frame: centre and half sizes in metres, yaw in radians.

    margin: the safety margin included in half, beyond the measured size and uncertainty.
    """
    id: str
    center: tuple
    half: tuple
    yaw: float = 0.
    margin: float = 0.

    def tight(self):
        """The same box without its safety margin: measured size and uncertainty only."""
        return Obstacle(self.id, self.center, tuple(np.asarray(self.half) - self.margin), self.yaw, 0.)

    @property
    def rotation(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    @property
    def top(self):
        return self.center[2] + self.half[2]


def tilted_half(half, tilt_deg):
    """Half sizes of a box that covers `half` tilted by tilt_deg about any horizontal axis.

    Perception reports how far an object is tilted but not about which axis, so each
    horizontal half grows as if the tilt were about the other horizontal axis, and the
    height grows by the larger horizontal half lifted at that angle.
    """
    hx, hy, hz = (float(v) for v in half)
    t = math.radians(min(abs(float(tilt_deg)), 90.))
    c, s = math.cos(t), math.sin(t)
    return np.array([max(hx, hx * c + hz * s), max(hy, hy * c + hz * s), hz * c + max(hx, hy) * s])


def obstacles_from_objects(objects, *, margin_mm, exclude=()):
    """Obstacle boxes for perceived objects (ObjectState dicts), grown by margin_mm and their uncertainty.

    exclude: ids that are not obstacles at all (held objects).
    """
    found = []
    for obj in objects:
        if obj["id"] in exclude:
            continue
        margin = float(margin_mm) / 1000
        grow = margin + float(obj.get("uncertainty_mm") or 0.) / 1000
        half = np.asarray(obj["size_mm"], dtype=float) / 2000
        if abs(float(obj.get("tilt_deg") or 0.)) > TILTED_DEG:
            half = tilted_half(half, obj["tilt_deg"])
        found.append(Obstacle(str(obj["id"]), tuple(np.asarray(obj["center_mm"], dtype=float) / 1000),
                              tuple(half + grow), math.radians(float(obj.get("yaw_deg") or 0.)), margin))
    return tuple(found)


def boxes_overlap(c1, r1, h1, c2, r2, h2):
    """Separating-axis test for two oriented boxes (rotation columns are the box axes)."""
    r = r1.T @ r2
    t = r1.T @ (np.asarray(c2) - np.asarray(c1))
    a = np.abs(r) + 1e-9
    h1, h2 = np.asarray(h1), np.asarray(h2)
    if np.any(np.abs(t) > h1 + a @ h2):
        return False
    if np.any(np.abs(r.T @ t) > a.T @ h1 + h2):
        return False
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = h1[i1] * a[i2, j] + h1[i2] * a[i1, j]
            rb = h2[j1] * a[i, j2] + h2[j2] * a[i, j1]
            if abs(t[i2] * r[i1, j] - t[i1] * r[i2, j]) > ra + rb:
                return False
    return True


def _below(model, body, ancestor):
    while body > 0:
        if body == ancestor:
            return True
        body = model.body_parentid[body]
    return False


class HandSweep:
    """One hand's collision shapes from the forearm down, posed on a scratch copy of the model."""

    def __init__(self, model, hand, data, carried=None):
        """carried: (offset from the fingertip midpoint, half sizes), metres, for a held object."""
        self.model, self.arm = model, ArmIndex(model, hand)
        first = model.body(f"{hand}_lower_arm").id
        self.geoms = np.array([g for g in range(model.ngeom) if _below(model, model.geom_bodyid[g], first)
                               and (model.geom_contype[g] or model.geom_conaffinity[g])])
        aabb = model.geom_aabb[self.geoms]
        self.local_center, self.half = aabb[:, :3], aabb[:, 3:]
        self.radius = np.linalg.norm(self.half, axis=1)
        self.carried = None if carried is None else (np.asarray(carried[0], float), np.asarray(carried[1], float))
        self.data = mj.MjData(model)
        self.data.qpos[:] = data.qpos

    def pose(self, arm_q):
        self.data.qpos[self.arm.qpos[:5]] = arm_q
        mj.mj_kinematics(self.model, self.data)

    def lowest_z(self):
        """The lowest point of the hand's collision shapes in the current pose (metres, station frame)."""
        rotations = self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)
        centers = self.data.geom_xpos[self.geoms] + np.einsum("nij,nj->ni", rotations, self.local_center)
        # A box's lowest corner sits this far below its centre: the sum of each axis's vertical reach.
        reach = np.einsum("nj,nj->n", np.abs(rotations[:, 2, :]), self.half)
        return float(np.min(centers[:, 2] - reach))

    def hits(self, obstacles, offset=None):
        """Ids of obstacles that any hand shape overlaps in the current pose, shifted by `offset` metres."""
        shift = np.zeros(3) if offset is None else np.asarray(offset, float)
        rotations = self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)
        centers = self.data.geom_xpos[self.geoms] + np.einsum("nij,nj->ni", rotations, self.local_center) + shift
        halves, radii = self.half, self.radius
        if self.carried is not None:
            held = self.arm.tip_mid(self.data) + self.carried[0] + shift
            centers = np.vstack([centers, held])
            rotations = np.concatenate([rotations, np.eye(3)[None]])
            halves = np.vstack([halves, self.carried[1]])
            radii = np.append(radii, np.linalg.norm(self.carried[1]))
        found = []
        for obstacle in obstacles:
            rotation, center, half = obstacle.rotation, np.asarray(obstacle.center), np.asarray(obstacle.half)
            near = np.flatnonzero(np.linalg.norm(centers - center, axis=1) <= radii + np.linalg.norm(half))
            if any(boxes_overlap(centers[k], rotations[k], halves[k], center, rotation, half) for k in near):
                found.append(obstacle.id)
        return found


def disallowed(hit_sets, obstacle_id, *, allow_start=True, allow_end=True, travel=None, window=END_WINDOW_M):
    """Indices where obstacle_id is hit outside an allowed opening or closing stretch.

    travel: cumulative fingertip travel (metres) at each sample; an allowed stretch ends
    once it has covered `window`. Without travel the stretches are unbounded.
    """
    n = len(hit_sets)
    total = None if travel is None else travel[-1]
    low, high = 0, n - 1
    if allow_start:
        while low < n and obstacle_id in hit_sets[low] and (travel is None or travel[low] <= window):
            low += 1
    if allow_end:
        while high >= 0 and obstacle_id in hit_sets[high] and (travel is None or total - travel[high] <= window):
            high -= 1
    return [i for i in range(low, high + 1) if obstacle_id in hit_sets[i]]


def first_block(sweep, samples, obstacles, *, allow_start=True, allow_end=True):
    """The first obstacle the sweep runs into, as {obstacle, index, of}, or None if the path is clear."""
    if not samples or not obstacles:
        return None
    hit_sets, travel, last = [], [], None
    for arm_q, offset in samples:
        sweep.pose(arm_q)
        hit_sets.append(set(sweep.hits(obstacles, offset)))
        tip = sweep.arm.tip_mid(sweep.data) + (0. if offset is None else np.asarray(offset, float))
        travel.append(0. if last is None else travel[-1] + float(np.linalg.norm(tip - last)))
        last = tip
    worst = None
    for obstacle in obstacles:
        bad = disallowed(hit_sets, obstacle.id, allow_start=allow_start, allow_end=allow_end, travel=travel)
        if bad and (worst is None or bad[0] < worst["index"]):
            worst = dict(obstacle=obstacle.id, index=bad[0], of=len(samples))
    return worst
