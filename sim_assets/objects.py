"""Free rigid boxes and painted regions for task-independent simulated scenes.

A SceneSpec describes what is on the table. `LiveSim(scene=spec)` builds it.
Object ids are opaque strings chosen by whoever samples the scene; nothing here
knows which object a task is about.
"""

from dataclasses import dataclass
import math
from xml.etree import ElementTree as ET

from sim_assets.scene import _camera, build_model


# Top face of the station table geom in sim_assets/scene.py (centre -.033, half height .023).
TABLE_TOP_Z = -.010


def _quat(yaw_rad):
    return f"{math.cos(yaw_rad/2):.8f} 0 0 {math.sin(yaw_rad/2):.8f}"


@dataclass(frozen=True)
class BoxSpec:
    """A free rigid box. size_m holds full lengths along its own x, y and z."""

    id: str
    label: str
    size_m: tuple
    center_m: tuple
    yaw_rad: float = 0.
    mass_kg: float = .08
    friction: tuple = (1.0, .005, .0001)
    rgba: tuple = (.80, .32, .22, 1)

    @property
    def body(self):
        return f"obj_{self.id}"

    @property
    def top_z(self):
        return self.center_m[2] + self.size_m[2]/2


@dataclass(frozen=True)
class RegionSpec:
    """A painted rectangle on the table. It has no collision geometry."""

    id: str
    label: str
    center_m: tuple          # x, y on the table
    half_size_m: tuple       # half lengths along its own x and y
    yaw_rad: float = 0.
    rgba: tuple = (.22, .50, .38, 1)


def resting_center(xy, size_m, below=None):
    """Centre for a box of `size_m` resting on the table, or on top of box `below`."""
    floor = TABLE_TOP_Z if below is None else below.top_z
    return (float(xy[0]), float(xy[1]), floor + size_m[2]/2)


def _rgba(values):
    return " ".join(str(v) for v in values)


def aim_tower_at_table(world):
    """Point the tower camera down at the work area, as the book scene does."""
    world.remove(world.find("camera[@name='tower']"))
    _camera(world, "tower", (0, -.059, .413), (0, .31, .04), 72)


def _add_region(world, region):
    cx, cy = region.center_m
    hx, hy = region.half_size_m
    c, s = math.cos(region.yaw_rad), math.sin(region.yaw_rad)
    line = .002
    for lx, ly, sx, sy in ((-hx, 0, line, hy), (hx, 0, line, hy), (0, -hy, hx, line), (0, hy, hx, line)):
        x, y = cx + c*lx - s*ly, cy + s*lx + c*ly
        ET.SubElement(world, "geom", type="box", size=f"{sx} {sy} .0001",
                      pos=f"{x} {y} {TABLE_TOP_Z+.0001}", quat=_quat(region.yaw_rad),
                      rgba=_rgba(region.rgba), contype="0", conaffinity="0")


def _add_box(world, box):
    body = ET.SubElement(world, "body", name=box.body, pos=" ".join(map(str, box.center_m)),
                         quat=_quat(box.yaw_rad))
    ET.SubElement(body, "freejoint", name=box.body)
    ET.SubElement(body, "geom", name=f"{box.body}_geom", type="box",
                  size=" ".join(str(v/2) for v in box.size_m), mass=str(box.mass_kg),
                  rgba=_rgba(box.rgba), friction=" ".join(map(str, box.friction)))


@dataclass(frozen=True)
class SceneSpec:
    """Objects and regions on the station table, ready for LiveSim(scene=spec)."""

    name: str
    objects: tuple = ()
    regions: tuple = ()
    initial_q_rad: dict | None = None

    def __post_init__(self):
        ids = [o.id for o in self.objects] + [r.id for r in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("Object and region ids must be unique within a scene.")

    def build(self):
        def add(world):
            aim_tower_at_table(world)
            for region in self.regions:
                _add_region(world, region)
            for box in self.objects:
                _add_box(world, box)

        model = build_model(objects=add)
        metadata = dict(
            scene=self.name,
            table_z_m=TABLE_TOP_Z,
            objects={o.id: dict(body=o.body, label=o.label, size_m=list(o.size_m)) for o in self.objects},
            regions={r.id: dict(label=r.label, center_m=list(r.center_m), half_size_m=list(r.half_size_m),
                                yaw_rad=r.yaw_rad) for r in self.regions},
        )
        if self.initial_q_rad is not None:
            metadata["initial_q_rad"] = {hand: list(q) for hand, q in self.initial_q_rad.items()}
        return model, metadata
