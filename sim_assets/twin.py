"""Station twin: both SO-101 arms and the cameras placed from the real station calibration,
with movable objects described by a scene file (board mm), for the real-arm bench.

The arms, cameras, joint ranges and table come from the station file (world/station.py), with the
same URDF origins as the real-arm driver, so joint angles are LeRobot degrees. Motor stiffness is lowered to match the real arms:
the real servos run P-only at a low gain and sag about 3 degrees under the raised arm's weight,
which the stock Menagerie gains do not reproduce.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from motion.kinematics import JOINTS as ROTARY, _ORIGINS
from perception.cameras import StationRays
from sim_assets.scene import SOURCE, _duplicate_arms
from sim_assets.scene_tools import CV_TO_MJ, _intrinsics, _metric, _numbers, _pose, _world_from_board, table_plane
from world import station as stations

ARM_KP = 9.0        # N m / rad: about 3 degrees of shoulder sag in the raised pose, as on the real arms
ARM_KV = 0.35
JAW_KP = 6.0

TEXTURES = Path(__file__).resolve().with_name("textures")
PRINTED = ".94 .94 .92 1"     # the printed parts: white, as on the arms this kit was built on
SERVO = ".12 .12 .13 1"
TABLE_TOP_M = 0.9             # half the table's width


def _dress(root, world):
    """How the twin looks: white printed arms with dark servos, a wooden table on a pale floor, a soft
    backdrop and shadows. Looks only: no size, mass or contact changes (the floor touches nothing)."""
    visual = root.find("visual")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1080")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="8")
    ET.SubElement(visual, "headlight", ambient=".44 .44 .45", diffuse=".2 .2 .2", specular=".05 .05 .05")
    ET.SubElement(visual, "map", znear=".003", zfar="15", haze=".25", shadowclip=".6", shadowscale=".5")
    ET.SubElement(visual, "rgba", haze=".93 .94 .96 1")
    asset = root.find("asset")
    for material in asset.findall("material"):
        dark = float(material.get("rgba", "1 1 1 1").split()[0]) < 0.5
        material.set("rgba", SERVO if dark else PRINTED)
        material.set("specular", ".45" if dark else ".25")
        material.set("shininess", ".6" if dark else ".35")
    ET.SubElement(asset, "texture", name="backdrop", type="skybox", builtin="gradient", rgb1=".98 .98 .99",
                  rgb2=".78 .82 .88", width="512", height="512")
    ET.SubElement(asset, "texture", name="wood", type="2d", file=str(TEXTURES / "wood.png"))
    ET.SubElement(asset, "material", name="table_wood", texture="wood", texuniform="true", texrepeat="1.6 1.6",
                  specular=".2", shininess=".3")
    ET.SubElement(asset, "texture", name="floor", type="2d", builtin="checker", rgb1=".88 .89 .91",
                  rgb2=".83 .84 .87", width="512", height="512")
    ET.SubElement(asset, "material", name="floor", texture="floor", texuniform="true", texrepeat="2 2",
                  specular=".05")
    ET.SubElement(world, "light", name="key", pos="-.8 -.4 1.9", dir=".3 .15 -1", directional="true",
                  diffuse=".42 .42 .40", specular=".2 .2 .2", castshadow="true")
    ET.SubElement(world, "light", name="fill", pos=".8 .6 1.2", dir="-.5 -.3 -1", directional="true",
                  diffuse=".22 .23 .26", specular="0 0 0", castshadow="false")
    ET.SubElement(world, "geom", name="floor", type="plane", size="4 4 .1", pos="0 .2 -.76", material="floor",
                  contype="0", conaffinity="0")


def _yaw_rotation(R_world_from_board, yaw_deg):
    yaw = np.radians(yaw_deg)
    x = R_world_from_board @ np.array([np.cos(yaw), np.sin(yaw), 0.0])
    x[2] = 0
    x /= np.linalg.norm(x)
    z = np.array([0, 0, 1.0])
    return np.column_stack([x, np.cross(z, x), z])


SOFT_SOLREF = ".04 1"   # plush: contacts give a few millimetres under a squeeze instead of the default stiffness


def _lying_axes(R, yaw):
    """Body axes for a thing lying on its side with its own z axis along yaw (board frame)."""
    axis = R @ np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
    axis[2] = 0
    axis /= np.linalg.norm(axis)
    x = np.array([0, 0, 1.0])
    return np.column_stack([x, np.cross(axis, x), axis])


def _open_box(parent, name, centre, half, wall, mass, colour, friction, floor_z):
    """An open box (opening up) as five plates: floor at floor_z, walls up to floor_z + 2 * half[2]."""
    cx, cy = centre
    top = floor_z + 2 * half[2]
    mid = (floor_z + top) / 2
    parts = [((cx, cy, floor_z + wall), (half[0], half[1], wall))]
    parts += [((cx + sx * (half[0] - wall), cy, mid), (wall, half[1], half[2])) for sx in (-1, 1)]
    parts += [((cx, cy + sy * (half[1] - wall), mid), (half[0], wall, half[2])) for sy in (-1, 1)]
    for k, (pos, part) in enumerate(parts):
        ET.SubElement(parent, "geom", name=f"{name}_{k}", type="box", pos=_numbers(pos), size=_numbers(part),
                      mass=str(mass / len(parts)), rgba=colour, friction=friction)


def _add_rich_object(world, body, spec, shape, size, mass, colour, friction, on_table, R, yaw):
    """Shapes beyond boxes and cylinders: bowl, ellipsoid (fruit, plush), tube (a pen cap), bottle, case.
    Returns False for a shape it does not know."""
    name = spec["id"]
    soft = dict(solref=SOFT_SOLREF) if spec.get("soft") else {}
    if shape == "bowl":                  # a round open bowl: a floor and a flared wall of 16 slanted plates
        _pose(body, _yaw_rotation(R, yaw), on_table)
        ET.SubElement(body, "freejoint", name=name)
        r1, height = size[0] / 2, size[2]
        r0 = float(spec.get("floor_mm", 0.55 * size[0] * 1000)) / 2000
        wall = float(spec.get("wall_mm", 2.5)) / 2000
        n = 16
        share = mass / (n + 1)
        ET.SubElement(body, "geom", name=f"{name}_floor", type="cylinder", size=_numbers([r0, wall]),
                      pos=_numbers([0, 0, wall]), mass=str(share), rgba=colour, friction=friction)
        slant = np.arctan2(r1 - r0, height)
        length = np.hypot(r1 - r0, height)
        width = 2 * np.pi * r1 / n * 1.08              # the rim's share of the circle: no gaps at the top
        for k in range(n):
            a = 2 * np.pi * k / n
            radial, tangent = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
            along = np.sin(slant) * radial + np.cos(slant) * np.array([0, 0, 1.0])
            centre = radial * (r0 + r1) / 2 + np.array([0, 0, height / 2 + 1.5 * wall])   # clear of the table
            normal = np.cross(along, tangent)
            ET.SubElement(body, "geom", name=f"{name}_{k}", type="box", pos=_numbers(centre),
                          xyaxes=_numbers(np.r_[tangent, normal]), size=_numbers([width / 2, wall, length / 2]),
                          mass=str(share), rgba=colour, friction=friction)
        return True
    if shape == "ellipsoid":             # fruit; plush with soft=True
        half = size / 2
        _pose(body, _yaw_rotation(R, yaw), on_table + [0, 0, half[2] + .0005])
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(body, "geom", name=name, type="ellipsoid", size=_numbers(half), mass=str(mass), rgba=colour,
                      friction=friction, condim="6", **soft)
        return True
    if shape == "tube":                  # a pen cap lying down: a hollow tube, closed at its +z end
        r_out, length = size[0] / 2, size[1]
        r_in = float(spec.get("bore_mm", 0.75 * size[0] * 1000)) / 2000
        _pose(body, _lying_axes(R, yaw), on_table + [0, 0, r_out + .0005])
        ET.SubElement(body, "freejoint", name=name)
        n, t = 10, r_out - r_in
        share = mass / (n + 1)
        for k in range(n):
            a = 2 * np.pi * k / n
            radial, tangent = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
            ET.SubElement(body, "geom", name=f"{name}_{k}", type="box", pos=_numbers(radial * (r_in + t / 2)),
                          xyaxes=_numbers(np.r_[radial, tangent]),
                          size=_numbers([t / 2, r_out * np.tan(np.pi / n) * 1.05, length / 2]),
                          mass=str(share), rgba=colour, friction=friction)
        ET.SubElement(body, "geom", name=f"{name}_end", type="cylinder", size=_numbers([r_out, t / 2]),
                      pos=_numbers([0, 0, length / 2 - t / 2]), mass=str(share), rgba=colour, friction=friction)
        return True
    if shape == "bottle":                # lying down, its cap toward yaw: a body, a neck and a cap
        r, length = size[0] / 2, size[1]  # mass_g: the empty bottle; water_g: the water, as weight low in it
        neck = float(spec.get("neck_mm", 0.45 * size[0] * 1000)) / 2000
        neck_len = 0.22 * length
        _pose(body, _lying_axes(R, yaw), on_table + [0, 0, r + .0005])
        ET.SubElement(body, "freejoint", name=name)
        body_len = length - neck_len
        ET.SubElement(body, "geom", name=name, type="cylinder", size=_numbers([r, body_len / 2]),
                      pos=_numbers([0, 0, -length / 2 + body_len / 2]), mass=str(mass * 0.9), rgba=colour,
                      friction=friction, condim="6")
        ET.SubElement(body, "geom", name=f"{name}_neck", type="cylinder", size=_numbers([neck, neck_len / 2]),
                      pos=_numbers([0, 0, length / 2 - neck_len / 2]), mass=str(mass * 0.1),
                      rgba=spec.get("cap_rgba", ".2 .4 .9 1"), friction=friction, condim="6")
        water = float(spec.get("water_g", 0)) / 1000
        if water > 0:                    # rigid stand-in for the water: it settles at the base when the bottle stands
            depth = min(body_len, water / (1000 * np.pi * (r * 0.95) ** 2))
            ET.SubElement(body, "geom", name=f"{name}_water", type="cylinder", size=_numbers([r * 0.9, depth / 2]),
                          pos=_numbers([0, 0, -length / 2 + depth / 2 + .002]), mass=str(water), contype="0",
                          conaffinity="0", rgba=".55 .75 .95 .5")
        return True
    if shape == "case":                  # a hinged case lying open: the base near, the lid beyond its far edge
        w, d, h = size
        wall = float(spec.get("wall_mm", 4)) / 2000
        lid_mass = float(spec.get("lid_g", 100)) / 1000
        _pose(body, _yaw_rotation(R, yaw), on_table)
        ET.SubElement(body, "freejoint", name=name)
        _open_box(body, name, (0, 0), (w / 2, d / 2, h / 2), wall, mass, colour, friction, 0.0)
        lid = ET.SubElement(body, "body", name=f"{name}_lid", pos=_numbers([0, d / 2, h]))
        ET.SubElement(lid, "joint", name=f"{name}_lid", type="hinge", axis="1 0 0", range=f"0 {np.pi:.5f}",
                      damping=".02", frictionloss=".004")
        _open_box(lid, f"{name}_lid", (0, d / 2), (w / 2, d / 2, h / 2), wall, lid_mass,
                  spec.get("lid_rgba", colour), friction, -h)
        return True
    return False


def _add_object(world, spec, to_world, R):
    """One movable thing from a scene entry. Shapes: box, cylinder, container (open box), and (see
    _add_rich_object) bowl, ellipsoid, tube, bottle, case."""
    name = spec["id"]
    shape = spec.get("shape", "box")
    size = np.asarray(spec["size_mm"], float) / 1000
    mass = float(spec.get("mass_g", 50)) / 1000
    colour = spec.get("rgba", ".6 .6 .6 1")
    friction = spec.get("friction", ".9 .005 .002")   # with condim 6: rolling resistance, so round things stop
    on_table = to_world(np.r_[spec["board_mm"][:2], 0.0])
    on_table[2] = 0.0
    body = ET.SubElement(world, "body", name=name)
    yaw = float(spec.get("yaw_deg", 0))
    if _add_rich_object(world, body, spec, shape, size, mass, colour, friction, on_table, R, yaw):
        return
    if shape == "cylinder" and spec.get("lying", True):
        radius, length = size[0] / 2, size[1]
        axis = R @ np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
        axis[2] = 0
        axis /= np.linalg.norm(axis)
        z = axis
        x = np.array([0, 0, 1.0])
        y = np.cross(z, x)
        _pose(body, np.column_stack([x, y, z]), on_table + [0, 0, radius + .0005])
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(body, "geom", name=name, type="cylinder", size=_numbers([radius, length / 2]),
                      mass=str(mass), rgba=colour, friction=friction, condim="6")
        return
    rotation = _yaw_rotation(R, yaw)
    if shape == "cylinder":
        radius, length = size[0] / 2, size[1]
        _pose(body, rotation, on_table + [0, 0, length / 2])
        ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(body, "geom", name=name, type="cylinder", size=_numbers([radius, length / 2]),
                      mass=str(mass), rgba=colour, friction=friction, condim="6")
        return
    half = size / 2
    _pose(body, rotation, on_table + [0, 0, half[2]])
    ET.SubElement(body, "freejoint", name=name)
    if shape == "container":
        wall = float(spec.get("wall_mm", 3)) / 2000
        parts = [((0, 0, -half[2] + wall), (half[0], half[1], wall))]
        parts += [((sx * (half[0] - wall), 0, 0), (wall, half[1], half[2])) for sx in (-1, 1)]
        parts += [((0, sy * (half[1] - wall), 0), (half[0], wall, half[2])) for sy in (-1, 1)]
        for k, (pos, part) in enumerate(parts):
            ET.SubElement(body, "geom", name=f"{name}_{k}", type="box", pos=_numbers(pos), size=_numbers(part),
                          mass=str(mass / len(parts)), rgba=colour, friction=friction)
        return
    ET.SubElement(body, "geom", name=name, type="box", size=_numbers(half), mass=str(mass), rgba=colour,
                  friction=friction, condim="4")


SHEET_MARGIN_SQUARES = 0.5    # white paper around the printed squares


def _add_sheet(root, world, spec, to_world, R):
    """The calibration sheet lying flat on the table: a textured plane a fraction of a millimetre above it.
    It touches nothing; the arms can cover it and cast shadows on it, as on a real table.
    spec: board_mm (its first square's outer corner), yaw_deg, square_mm."""
    import cv2
    from perception import charuco, sheet
    px = 100
    board = sheet.image(px)
    m = int(SHEET_MARGIN_SQUARES * px)
    paper = cv2.copyMakeBorder(board, m, m, m, m, cv2.BORDER_CONSTANT, value=255)
    cache = Path(__file__).resolve().parents[1] / ".cache" / "twin"
    cache.mkdir(parents=True, exist_ok=True)
    texture = cache / "charuco-sheet.png"
    cv2.imwrite(str(texture), paper)
    square = float(spec.get("square_mm", 28.93)) / 1000
    half = np.array([charuco.COLS, charuco.ROWS]) / 2 + SHEET_MARGIN_SQUARES
    asset = root.find("asset")
    ET.SubElement(asset, "texture", name=f"{spec['id']}_tex", type="2d", file=str(texture))
    ET.SubElement(asset, "material", name=f"{spec['id']}_mat", texture=f"{spec['id']}_tex", texrepeat="1 1",
                  texuniform="false", specular=".1", shininess=".1")
    yaw = np.radians(float(spec.get("yaw_deg", 0)))
    x_axis = R @ np.array([np.cos(yaw), np.sin(yaw), 0.0])     # the sheet's rows, in the world
    y_axis = R @ np.array([-np.sin(yaw), np.cos(yaw), 0.0])    # its columns (board +y)
    x_axis[2] = y_axis[2] = 0.0                                # flat on the twin's table
    x_axis /= np.linalg.norm(x_axis)
    y_axis -= (y_axis @ x_axis) * x_axis
    y_axis /= np.linalg.norm(y_axis)
    corner = to_world(np.r_[spec["board_mm"][:2], 0.0])
    centre = corner + (x_axis * (half[0] - SHEET_MARGIN_SQUARES) + y_axis * (half[1] - SHEET_MARGIN_SQUARES)) * square
    centre[2] = 0.0004
    z = np.cross(x_axis, y_axis)
    if z[2] < 0:                       # a plane shows its +z face: keep it facing up, the picture the right way
        y_axis, z = -y_axis, -z
    ET.SubElement(world, "geom", name=spec["id"], type="plane", size=_numbers([*(half * square), 0.001]),
                  pos=_numbers(centre), xyaxes=_numbers(np.r_[x_axis, y_axis]), material=f"{spec['id']}_mat",
                  contype="0", conaffinity="0")


def build_twin_model(objects):
    """Return (MjModel, metadata) for the station with the given scene objects."""
    station = stations.current()
    if station.hands != ("left", "right"):
        raise ValueError("The twin needs a station with two arms for now; one-arm twins come in phase 2.")
    bases = {side: stations.board_from_base(side) for side in station.hands}
    world_from_board = _world_from_board(bases, table_plane(station.table))
    R = world_from_board[:3, :3]

    def to_world(points):
        return np.asarray(points, float) @ R.T / 1000 + world_from_board[:3, 3]

    root = ET.parse(SOURCE / "so101.xml").getroot()
    root.set("model", "SO-101 station twin")
    root.find("compiler").set("meshdir", str((SOURCE / "assets").resolve()))
    _duplicate_arms(root)
    world = root.find("worldbody")
    _dress(root, world)
    ET.SubElement(world, "geom", name="table", type="box", size=f"{TABLE_TOP_M} {TABLE_TOP_M} .023", pos="0 .2 -.023",
                  material="table_wood", friction=".8 .005 .0001")
    for side, board_from_base in bases.items():
        arm = world.find(f"body[@name='{side}_base']")
        base_pose = world_from_board @ _metric(board_from_base)
        _pose(arm, base_pose[:3, :3], base_pose[:3, 3])
        for body_name, (offset, rotation) in zip(
                ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper"), _ORIGINS, strict=True):
            _pose(arm.find(f".//body[@name='{side}_{body_name}']"), rotation, offset)
        for j in ROTARY:
            limits = np.radians(station.arms[side].joint_limits_deg[j])
            arm.find(f".//joint[@name='{side}_{j}']").set("range", _numbers(limits))
            root.find(f"actuator/position[@name='{side}_{j}']").set("ctrlrange", _numbers(limits))
        gripper = arm.find(f".//body[@name='{side}_gripper']")
        gripper.remove(gripper.find(f"body[@name='{side}_camera_mount']"))
        camera_from_flange = stations.wrist_mount(side)
        if camera_from_flange is None:      # no wrist camera on this hand
            continue
        mount = ET.SubElement(gripper, "body", name=f"{side}_camera_mount")
        flange_from_cv = _metric(np.linalg.inv(camera_from_flange))
        _pose(mount, flange_from_cv[:3, :3] @ CV_TO_MJ, flange_from_cv[:3, 3])
        cam = ET.SubElement(mount, "camera", name=f"{side}_wrist")
        _intrinsics(cam, side + "_wrist")
        ET.SubElement(mount, "geom", type="box", name=f"{side}_camera_housing", size=".018 .017 .005",
                      pos="0 0 .010", mass=".015", rgba=".08 .09 .10 1")
        # The bracket that holds the camera out from the hand (looks only; motion.body models it for clearance).
        from motion.body import HAND_EDGE_MM
        t = flange_from_cv[:3, 3]
        root_mm = np.array([t[0] * 1000, min(HAND_EDGE_MM, t[1] * 1000), t[2] * 1000])
        ET.SubElement(gripper, "geom", type="capsule", name=f"{side}_camera_bracket", size=".005",
                      fromto=_numbers(np.r_[root_mm / 1000, t]), rgba=".2 .2 .22 1", contype="0", conaffinity="0",
                      mass="0")
    camera_from_board = np.eye(4)
    camera_from_board[:3] = StationRays().tower
    tower_pose = world_from_board @ _metric(np.linalg.inv(camera_from_board))
    tower = ET.SubElement(world, "camera", name="tower")
    _pose(tower, tower_pose[:3, :3] @ CV_TO_MJ, tower_pose[:3, 3])
    _intrinsics(tower, "tower")
    # The tower's pole, so the arms can strike it here as they can on the station (motion.body's estimate:
    # behind the camera and stopping below it, out of the tower camera's view).
    from motion.body import (TOWER_POLE_BEHIND_MM, TOWER_POLE_BELOW_CAMERA_MM, TOWER_POLE_RADIUS_MM,
                             tower_behind_board, tower_camera_board_mm)
    head = tower_camera_board_mm() + tower_behind_board() * TOWER_POLE_BEHIND_MM
    ends = [np.array([head[0], head[1], 0.0]), head + np.array([0.0, 0.0, TOWER_POLE_BELOW_CAMERA_MM])]
    ends = [world_from_board[:3, :3] @ (e / 1000) + world_from_board[:3, 3] for e in ends]
    ET.SubElement(world, "geom", name="tower_pole", type="capsule", fromto=_numbers(np.r_[ends[0], ends[1]]),
                  size=f"{TOWER_POLE_RADIUS_MM / 1000:.4f}", rgba=".55 .55 .58 1")
    for spec in objects:
        if spec.get("shape") == "sheet":
            _add_sheet(root, world, spec, to_world, R)
        else:
            _add_object(world, spec, to_world, R)
    for actuator in root.find("actuator"):
        name = actuator.get("name")
        jaw = name.endswith("gripper")
        actuator.attrib.pop("class", None)
        actuator.set("kp", str(JAW_KP if jaw else ARM_KP))
        actuator.set("kv", str(ARM_KV * (0.5 if jaw else 1)))
        actuator.set("forcerange", "-2.94 2.94")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, dict(world_from_board_m=world_from_board.tolist(), objects=[o["id"] for o in objects])
