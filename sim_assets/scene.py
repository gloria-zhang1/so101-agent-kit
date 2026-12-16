"""Build a bimanual station from the unmodified MuJoCo Menagerie SO-101 follower."""

from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np


SOURCE = Path(__file__).parent / "robotstudio_so101"


def _camera(world, name, position, look_at, fovy):
    """Fixed world camera with a level horizon."""
    forward = np.asarray(look_at) - position
    right = np.cross(forward, [0, 0, 1])
    up = np.cross(right, forward)
    axes = np.concatenate([right / np.linalg.norm(right), up / np.linalg.norm(up)])
    ET.SubElement(world, "camera", name=name, pos=" ".join(map(str, position)),
                  xyaxes=" ".join(map(str, axes)), fovy=str(fovy))


def _wrist_mount(base, side):
    # The kit here has a rolled sensor on the left of the fixed gripper.
    # This fixed bracket approximates its installation. It does not track or
    # aim at the marker. The two axes use gripper coordinates (x right, y up).
    gripper = base.find(f".//body[@name='{side}_gripper']")
    mount = gripper.find(f"body[@name='{side}_camera_mount']")
    gripper.remove(mount)
    mount = ET.SubElement(gripper, "body", name=f"{side}_camera_mount")
    ET.SubElement(mount, "geom", type="capsule", fromto="0 .014 -.035  0 .053 -.048",
                  size=".004", mass=".006", rgba=".22 .25 .27 1")
    sensor = ET.SubElement(mount, "body", name=f"{side}_sensor", pos="-.00296 .05436 -.05310",
                           xyaxes=".86499950 .04214105 -.5   -.04866029 .99881539 0")
    ET.SubElement(sensor, "camera", name=f"{side}_wrist", pos="0 0 0", fovy="58")
    ET.SubElement(sensor, "geom", type="box", size=".018 .017 .005", pos="0 0 .012",
                  rgba=".075 .09 .10 1", mass=".014")
    ET.SubElement(sensor, "geom", type="cylinder", size=".007 .003", pos="0 0 .0035",
                  rgba=".14 .18 .20 1", mass=".001")


def _duplicate_arms(root):
    world = root.find("worldbody")
    actuators = root.find("actuator")
    source_arm = world.find("body")
    source_actuators = list(actuators)
    world.remove(source_arm)
    actuators.clear()
    for side, x in (("left", -.105), ("right", .105)):
        arm = deepcopy(source_arm)
        arm.set("pos", f"{x} 0 .010")
        arm.set("quat", ".70710678 0 0 .70710678")
        for element in arm.iter():
            if "name" in element.attrib:
                element.set("name", f"{side}_{element.get('name')}")
        _wrist_mount(arm, side)
        world.append(arm)
        for original in source_actuators:
            actuator = deepcopy(original)
            for attr in ("joint", "name"):
                actuator.set(attr, f"{side}_{original.get(attr)}")
            actuators.append(actuator)


def _inspection_card(world):
    # The printed strokes are modeled on the face of the card. Every view
    # obtains its pixels through the renderer, including occlusion and roll.
    target = ET.SubElement(world, "body", name="target", mocap="true", pos=".020 .84 .370")
    ET.SubElement(target, "geom", type="box", size=".085 .002 .050", pos=".036 0 0",
                  rgba=".96 .95 .91 1")
    ET.SubElement(target, "geom", name="marker", type="cylinder", size=".032 .001",
                  pos="0 -.0032 0", quat=".70710678 .70710678 0 0", rgba=".82 .018 .010 1")
    strokes = [
        ((.034, -.022), (.034, .022)), ((.034, -.001), (.061, .022)),
        ((.034, -.001), (.062, -.022)), ((.074, .022), (.103, .022)),
        ((.103, .022), (.080, -.022)),
    ]
    for (ax, az), (bx, bz) in strokes:
        ET.SubElement(target, "geom", type="capsule", size=".0029",
                      fromto=f"{ax} -.003 {az} {bx} -.003 {bz}", rgba=".025 .029 .035 1",
                      contype="0", conaffinity="0")
    ET.SubElement(target, "geom", type="cylinder", size=".006 .183", pos=".04 .008 -.184",
                  rgba=".43 .46 .48 1")
    ET.SubElement(target, "geom", type="box", size=".062 .042 .006", pos=".04 .008 -.374",
                  rgba=".21 .24 .26 1")


def build_model(objects=_inspection_card):
    root = ET.parse(SOURCE / "so101.xml").getroot()
    root.set("model", "SO-101 two-follower inspection station")
    root.find("compiler").set("meshdir", str((SOURCE / "assets").resolve()))
    _duplicate_arms(root)
    world = root.find("worldbody")
    visual = root.find("visual")
    ET.SubElement(visual, "global", offwidth="960", offheight="640")
    ET.SubElement(visual, "quality", shadowsize="2048")
    ET.SubElement(visual, "headlight", ambient=".43 .43 .43", diffuse=".45 .45 .45", specular=".04 .04 .04")
    ET.SubElement(visual, "map", znear=".003", zfar="15")
    ET.SubElement(root, "statistic", center="0 .34 .22", extent="1.15")
    ET.SubElement(root.find("asset"), "texture", type="skybox", builtin="gradient", width="256",
                  height="1536", rgb1=".36 .44 .51", rgb2=".78 .79 .77")
    ET.SubElement(world, "light", pos="-.8 -.4 1.9", dir=".3 .15 -1", diffuse=".64 .63 .59",
                  specular=".08 .08 .08", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .02",
                  pos="0 0 -.74", rgba=".38 .42 .44 1")
    ET.SubElement(world, "geom", name="table", type="box", size=".58 .69 .023",
                  pos="0 .34 -.033", rgba=".58 .49 .38 1")
    for x in (-.50, .50):
        for y in (-.23, .92):
            ET.SubElement(world, "geom", type="box", size=".024 .024 .335",
                          pos=f"{x} {y} -.391", rgba=".26 .28 .28 1")
    ET.SubElement(world, "geom", name="base_plate", type="box", size=".233 .151 .010",
                  pos="0 .008 0", rgba=".86 .87 .85 1")
    ET.SubElement(world, "geom", name="tower_column", type="box", size=".016 .018 .197",
                  pos="0 -.082 .207", rgba=".86 .87 .85 1")
    ET.SubElement(world, "geom", name="tower_camera_housing", type="box", size=".027 .015 .019",
                  pos="0 -.079 .411", rgba=".085 .095 .10 1")
    _camera(world, "tower", (0, -.059, .413), (0, .47, .29), 68)
    _camera(world, "overview", (.83, -.72, .78), (0, .32, .20), 43)
    objects(world)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
