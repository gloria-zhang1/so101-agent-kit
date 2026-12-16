"""The station folder: reading it, and the reasons it gives when something is missing or wrong."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from world import station

EXAMPLE = Path(__file__).resolve().parents[1] / "stations" / "example-bimanual-rack"


def copy_example(tmp_path, toml=None):
    folder = tmp_path / "station"
    shutil.copytree(EXAMPLE, folder)
    if toml is not None:
        (folder / "station.toml").write_text(toml)
    return folder


ONE_ARM = """
[[arms]]
name = "right"
port = "/dev/tty.usbmodem1"
lerobot_id = "my_follower"

[cameras.tower]
device = 0
"""


def test_example_station_reads():
    s = station.load(EXAMPLE)
    assert s.hands == ("left", "right") and s.two_hands
    assert s.tower.device == 1 and s.tower.arm is None
    assert s.wrist_camera("left").name == "left_wrist" and s.wrist_camera("right").device == 2
    assert s.tower.camera_from_board_mm.shape == (3, 4)
    assert s.arms["left"].board_from_base_mm.shape == (4, 4)
    # The bases sit about 285 mm apart on the rack.
    gap = np.linalg.norm(s.arms["left"].board_from_base_mm[:3, 3] - s.arms["right"].board_from_base_mm[:3, 3])
    assert 250 < gap < 320
    # The example's measurements are complete; its placeholder ports and its being an example (measured
    # on another station) are what stand between it and a real run.
    assert s.geometry_problems() == []
    problems = s.problems()
    assert problems and all("port" in p or "example" in p for p in problems)


def test_one_arm_station(tmp_path):
    s = station.load(copy_example(tmp_path, ONE_ARM))
    assert s.hands == ("right",) and not s.two_hands
    assert s.wrist_camera("right") is None
    assert s.geometry_problems() == []   # the right base and the overhead camera come from calibration.json
    assert not s.calibrated and "example" in " ".join(s.problems())


def test_no_overhead_camera_is_a_problem(tmp_path):
    toml = ONE_ARM.replace("[cameras.tower]", "[cameras.right_wrist]\narm = \"right\"")
    s = station.load(copy_example(tmp_path, toml))
    assert any("overhead camera" in p for p in s.problems(real=False))


def test_uncalibrated_station_says_what_to_measure(tmp_path):
    folder = copy_example(tmp_path, ONE_ARM)
    (folder / "calibration.json").unlink()
    s = station.load(folder)
    assert s.problems(real=False) == []          # setup can start
    text = " ".join(s.problems())
    assert "table plane" in text and "overhead camera's lens" in text and "right arm's base" in text


@pytest.mark.parametrize("toml, words", [
    (ONE_ARM.replace('name = "right"', 'name = "arm1"'), "left\" or \"right"),
    (ONE_ARM + '\n[cameras.left_wrist]\ndevice = 3\narm = "left"\n', "isn't listed"),
    (ONE_ARM + '\n[cameras.right_wrist]\ndevice = 0\narm = "right"\n', "share one device"),
    (ONE_ARM.replace('lerobot_id = "my_follower"', ""), "lerobot_id"),
    ("", "one or two arms"),
])
def test_bad_hardware_lists_are_refused_with_a_reason(tmp_path, toml, words):
    with pytest.raises(station.StationError, match=None) as err:
        station.load(copy_example(tmp_path, toml))
    assert words in str(err.value)


def test_a_bent_base_pose_is_refused(tmp_path):
    folder = copy_example(tmp_path)
    data = json.loads((folder / "calibration.json").read_text())
    data["arms"]["left"]["board_from_base_mm"][0][0] = 2.0
    (folder / "calibration.json").write_text(json.dumps(data))
    with pytest.raises(station.StationError, match="proper rotation"):
        station.load(folder)


def test_missing_folder_says_how_to_start(tmp_path):
    with pytest.raises(station.StationError, match="Copy one from stations/"):
        station.load(tmp_path / "nowhere")


def test_a_copied_example_calibration_is_refused_for_the_real_arms(tmp_path):
    """Someone who copies the example and fills in real ports must not drive their arms with another
    station's geometry: the arms would reach for the wrong places."""
    folder = copy_example(tmp_path)
    toml = (folder / "station.toml").read_text()
    toml = toml.replace("/dev/tty.usbmodemXXXXXXXX", "/dev/tty.usbmodemA", 1).replace("/dev/tty.usbmodemXXXXXXXX", "/dev/tty.usbmodemB", 1)
    (folder / "station.toml").write_text(toml)
    problems = station.load(folder).problems(real=True)
    assert len(problems) == 1 and "example" in problems[0] and "measure your own" in problems[0]
    assert station.load(folder).problems(real=False) == []


def test_the_motors_only_need_their_ports_and_ids(tmp_path):
    """A copied example with real ports can't run the real arms (not measured), but its motors can be driven:
    hello's first dance, one arm at a time, needs only each arm's port and LeRobot id."""
    folder = copy_example(tmp_path)
    toml = (folder / "station.toml").read_text()
    (folder / "station.toml").write_text(toml.replace("/dev/tty.usbmodemXXXXXXXX", "/dev/tty.usbmodemA", 1)
                                         .replace("/dev/tty.usbmodemXXXXXXXX", "/dev/tty.usbmodemB", 1))
    here = station.load(folder)
    assert here.problems(real=True) and here.motor_problems() == []
    (folder / "station.toml").write_text(toml.replace("/dev/tty.usbmodemXXXXXXXX", "/dev/tty.usbmodemA", 1))
    assert any("placeholder" in p for p in station.load(folder).motor_problems())
