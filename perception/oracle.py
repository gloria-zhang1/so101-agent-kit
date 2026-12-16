"""Noisy object poses read from the simulator, clearly labelled as an oracle.

This stands in for camera perception while skills and strategy are built in
simulation. It reports only what a camera system could plausibly estimate:
pose, size, and what an object rests on. It never reports mass, friction,
forces, grasp state, or which object a task is about.
"""

import math

import numpy as np

from harness.contracts import FRAME, ObjectState, Region, to_mm
from sim_assets.mujoco_station import SIDES


def _wrap_deg(angle):
    return (angle + 180.) % 360. - 180.


def _box_size_m(model, body_id):
    geoms = [g for g in np.flatnonzero(model.geom_bodyid == body_id)
             if model.geom_type[g] == 6 and model.geom_contype[g]]  # mjGEOM_BOX with collision
    return (2 * model.geom_size[geoms[0]]).tolist()


def _legacy_book_objects(sim):
    """Objects for the original book scenes, which predate SceneSpec metadata."""
    objects = {}
    index = 1
    for side in SIDES:
        for kind, label in (("stack", f"lower stack on the {side}"), ("book", f"top book on the {side} stack")):
            body = sim.model.body(f"{side}_{kind}").id
            objects[f"o{index}"] = dict(body=f"{side}_{kind}", label=label,
                                        size_m=_box_size_m(sim.model, body))
            index += 1
    return objects


class OraclePerception:
    source = "sim-oracle"

    def __init__(self, sim, *, rng=None, pos_sigma_mm=3., yaw_sigma_deg=3., size_bias=.05, dropout=0.,
                 bias_mm=None):
        """bias_mm: a fixed offset added to every reported position, like a camera-to-arm calibration
        error. It is not reflected in uncertainty_mm: a real station does not know its own bias."""
        self.sim = sim
        self._rng = rng if rng is not None else np.random.default_rng(0)
        self.bias_mm = np.zeros(3) if bias_mm is None else np.asarray(bias_mm, dtype=float)
        self.pos_sigma_mm = float(pos_sigma_mm)
        self.yaw_sigma_deg = float(yaw_sigma_deg)
        self.dropout = float(dropout)
        metadata = sim.scene_metadata
        table = metadata.get("objects") or _legacy_book_objects(sim)
        self._objects = {}
        for object_id, info in sorted(table.items()):
            body = sim.model.body(info["body"]).id
            # A fixed per-object size error, like a consistently miscalibrated estimate.
            scale = 1 + self._rng.uniform(-size_bias, size_bias, 3)
            self._objects[object_id] = dict(body=body, label=info["label"],
                                            size_mm=[round(float(1000*s*k), 1) for s, k in zip(info["size_m"], scale)])
        self._table_geom = sim.model.geom("table").id
        self._body_to_id = {v["body"]: k for k, v in self._objects.items()}
        self._regions = []
        for region_id, info in sorted(metadata.get("regions", {}).items()):
            offset = self._rng.normal(0, self.pos_sigma_mm, 2)
            center = [1000*info["center_m"][0] + offset[0] + self.bias_mm[0],
                      1000*info["center_m"][1] + offset[1] + self.bias_mm[1], 1000*metadata["table_z_m"]]
            self._regions.append(Region(id=region_id, label=info["label"],
                                        center_mm=[round(float(v), 1) for v in center],
                                        half_size_mm=[round(float(1000*v), 1) for v in info["half_size_m"]],
                                        yaw_deg=round(math.degrees(info.get("yaw_rad", 0.)), 1)))

    def _support(self, body):
        """What the object rests on: the table, another perceived object, or None."""
        model, data = self.sim.model, self.sim.data
        z = data.xpos[body][2]
        support = None
        for contact in data.contact:
            if contact.dist > 0:
                continue
            a, b = (model.geom_bodyid[g] for g in contact.geom)
            if body not in (a, b):
                continue
            other = b if a == body else a
            if self._table_geom in contact.geom:
                return "table"
            if other in self._body_to_id and data.xpos[other][2] < z:
                support = self._body_to_id[other]
        return support

    def _measure(self, object_id):
        info = self._objects[object_id]
        data = self.sim.data
        body = info["body"]
        rot = data.xmat[body].reshape(3, 3)
        center = to_mm(data.xpos[body])
        noisy = [round(float(c + n + b), 1)
                 for c, n, b in zip(center, self._rng.normal(0, self.pos_sigma_mm, 3), self.bias_mm)]
        yaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0])) + self._rng.normal(0, self.yaw_sigma_deg)
        tilt = math.degrees(math.acos(float(np.clip(rot[2, 2], -1, 1))))
        return ObjectState(id=object_id, label=info["label"], kind="object", frame=FRAME,
                           center_mm=noisy, yaw_deg=round(float(_wrap_deg(yaw)), 1), tilt_deg=round(float(tilt), 1),
                           size_mm=list(info["size_mm"]), resting_on=self._support(body),
                           uncertainty_mm=self.pos_sigma_mm, stamp_s=round(float(data.time), 3),
                           source=self.source)

    def _visible(self):
        return not (self.dropout and self._rng.random() < self.dropout)

    def snapshot(self):
        objects = [self._measure(i) for i in self._objects if self._visible()]
        return dict(stamp_s=round(float(self.sim.data.time), 3), frame=FRAME, source=self.source,
                    objects=objects, regions=[dict(r) for r in self._regions])

    def track(self, object_id):
        if object_id not in self._objects or not self._visible():
            return None
        return self._measure(object_id)
