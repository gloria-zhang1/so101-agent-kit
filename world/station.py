"""The station: what hardware this station has, and where it is.

A station is one folder holding two files:

  station.toml      The hardware. Lists the arms (each with its serial port and LeRobot
                    calibration id) and the cameras (each with its device index, plus the
                    arm that carries it, if any). Written by hand or by setup.
  calibration.json  The geometry, measured by setup. Holds the table plane, each camera's
                    lens, the overhead camera's pose, and where each arm's base sits.

Geometry is in millimetres, in the board frame. The board frame is the calibration
sheet's frame as it lay on the table during setup. Its +Z points DOWN, into the table
(OpenCV's board convention), so a point h mm above the table is h mm toward -Z.

Nothing about one particular station is written into the code. It all comes from this
folder. A station with no calibration.json can still be checked and set up, but it
cannot run the real arms. `problems()` says what is missing, in sentences a person or
the run-time model can act on.

v1 limits (open-source plan, 2026-12-15):
  - one or two follower arms, named "left" and "right" (a one-arm station uses either name);
  - exactly one overhead camera, called the tower, which is required;
  - wrist cameras are optional.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tomllib

import numpy as np

KIT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = KIT_ROOT / "stations" / "example-bimanual-rack"
FORMAT = "so101-agent-kit/station-calibration/1"
ARM_NAMES = ("left", "right")
TOWER = "tower"     # the overhead camera; required


class StationError(ValueError):
    """The station folder can't be read. The message says what to fix."""


@dataclass(frozen=True)
class Lens:
    camera_matrix_px: np.ndarray       # 3 x 3
    distortion_opencv: np.ndarray      # OpenCV distortion coefficients
    region_px: np.ndarray              # N x 2 polygon: the part of the picture the lens model covers
    image_size: tuple[int, int]        # width, height in pixels


@dataclass(frozen=True)
class Camera:
    name: str
    device: int                        # OpenCV device index
    arm: str | None                    # the arm that carries it; None for a fixed camera
    lens: Lens | None = None
    camera_from_board_mm: np.ndarray | None = None   # 3 x 4, fixed cameras only
    camera_from_flange_mm: np.ndarray | None = None  # 4 x 4, cameras on an arm
    lens_quality: str | None = None    # how far the lens model can be trusted, in words
    mount_quality: str | None = None   # the same for camera_from_flange_mm


@dataclass(frozen=True)
class Arm:
    name: str
    port: str
    lerobot_id: str
    board_from_base_mm: np.ndarray | None = None     # 4 x 4
    joint_limits_deg: dict | None = None             # joint -> (low, high), the five rotary joints


@dataclass(frozen=True)
class Table:
    normal: np.ndarray                 # the plane is normal . p = offset_mm (p in board mm)
    offset_mm: float
    hull_board_mm: np.ndarray          # N x 2: the measured part of the table


@dataclass(frozen=True)
class Station:
    folder: Path
    name: str
    arms: dict[str, Arm]
    cameras: dict[str, Camera]
    table: Table | None = None
    notes: dict = field(default_factory=dict)

    @property
    def hands(self) -> tuple[str, ...]:
        return tuple(name for name in ARM_NAMES if name in self.arms)

    @property
    def two_hands(self) -> bool:
        return len(self.arms) == 2

    @property
    def tower(self) -> Camera | None:
        return self.cameras.get(TOWER)

    def wrist_camera(self, hand: str) -> Camera | None:
        return next((c for c in self.cameras.values() if c.arm == hand), None)

    @property
    def calibrated(self) -> bool:
        return not self.problems(real=True)

    def problems(self, real: bool = True) -> list[str]:
        """What stops this station from running the real arms. Empty when it can run.
        With real=False, only the hardware list is checked (enough for setup)."""
        out = []
        if self.tower is None:
            out.append("No overhead camera is listed. v1 needs one: add [cameras.tower] "
                       "with its device index to station.toml.")
        if not real:
            return out
        out += self.geometry_problems()
        if self.notes.get("example"):
            out.append("calibration.json is an example, measured on another station: " + self.notes["example"])
        return out + self.motor_problems()

    def motor_problems(self) -> list[str]:
        """What stops the arms' motors being driven at all: each arm's own serial port and LeRobot id. Only
        hello's dance, one arm at a time, runs on a station with these settled and its geometry not yet
        measured (harness/hello.py); everything else on the real arms needs problems() empty."""
        out = []
        ports = [arm.port for arm in self.arms.values() if "XXXX" not in arm.port]   # placeholders are reported below
        if len(ports) != len(set(ports)):
            out.append("Two arms share one serial port in station.toml. Each arm has its own; "
                       "LeRobot's lerobot-find-port finds them.")
        for arm in self.arms.values():
            if "XXXX" in arm.port:
                out.append(f"The {arm.name} arm's port is still the placeholder. Put its serial port "
                           "in station.toml (LeRobot's lerobot-find-port finds it).")
            if not arm.lerobot_id:
                out.append(f"The {arm.name} arm has no lerobot_id in station.toml: the id its LeRobot motor "
                           "calibration was saved under.")
        return out

    def geometry_problems(self) -> list[str]:
        """What is not measured. The camera maths and the twin need none of these missing; an example's
        measurements are enough for them (the real arms also need the station's own, see problems)."""
        out = []
        if self.table is None:
            out.append("The table plane is not measured. Run the station calibration (docs/SETUP.md).")
        tower = self.tower
        if tower is not None and (tower.lens is None or tower.camera_from_board_mm is None):
            out.append("The overhead camera's lens or position is not measured. Run the station "
                       "calibration (docs/SETUP.md) with the calibration sheet flat on the table.")
        for arm in self.arms.values():
            if arm.board_from_base_mm is None:
                out.append(f"Where the {arm.name} arm's base sits is not measured. Run the "
                           "station calibration (docs/SETUP.md).")
        return out


def default_folder() -> Path:
    """$SO101_STATION when set, else the kit's own station/ folder (each user's; not in git)."""
    return Path(os.environ.get("SO101_STATION") or KIT_ROOT / "station")


def _matrix(value, shape, what):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise StationError(f"{what} must be a {shape[0]} x {shape[1]} matrix of numbers.")
    rotation = a[:3, :3]
    if abs(np.linalg.det(rotation) - 1) > 2e-3 or np.abs(rotation @ rotation.T - np.eye(3)).max() > 5e-3:
        raise StationError(f"{what} does not hold a proper rotation. Re-run the station calibration.")
    return a


def _lens(row, what):
    if row is None:
        return None
    try:
        lens = Lens(np.asarray(row["camera_matrix_px"], float).reshape(3, 3),
                    np.asarray(row["distortion_opencv"], float).ravel(),
                    np.asarray(row["region_px"], float).reshape(-1, 2),
                    tuple(int(v) for v in row["image_size"]))
    except (KeyError, ValueError, TypeError) as exc:
        raise StationError(f"{what}'s lens is incomplete ({exc}). Re-run the lens calibration.") from exc
    if len(lens.region_px) < 3 or len(lens.image_size) != 2:
        raise StationError(f"{what}'s lens needs a region of 3 or more pixels and an image size.")
    return lens


_CURRENT: Station | None = None


def current() -> Station:
    """The station this process works with, read once.

    This is default_folder(), or the example rack when that folder doesn't exist. The
    example is enough for the twin. The real arms refuse it, because its ports are
    placeholders (see Station.problems).
    """
    global _CURRENT
    if _CURRENT is None:
        folder = default_folder()
        if not (folder / "station.toml").exists() and "SO101_STATION" not in os.environ:
            folder = EXAMPLE
        _CURRENT = load(folder)
    return _CURRENT


def use(folder: Path | str | None) -> Station | None:
    """Switch the process to another station folder (None: read the default again)."""
    global _CURRENT
    _CURRENT = None if folder is None else load(folder)
    return _CURRENT


def load(folder: Path | str | None = None) -> Station:
    """Read a station folder. Raises StationError with a plain reason when it can't."""
    folder = Path(folder) if folder is not None else default_folder()
    path = folder / "station.toml"
    if not path.exists():
        raise StationError(f"No station.toml in {folder}. Copy one from stations/ (docs/SETUP.md).")
    try:
        hardware = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise StationError(f"station.toml can't be read: {exc}.") from exc

    geometry = {}
    calibration = folder / "calibration.json"
    if calibration.exists():
        geometry = json.loads(calibration.read_text())
        if geometry.get("format") != FORMAT:
            raise StationError(f"calibration.json is not in the {FORMAT} format.")

    arms = {}
    rows = hardware.get("arms", [])
    if not 1 <= len(rows) <= 2:
        raise StationError("List one or two arms in station.toml ([[arms]] sections).")
    for row in rows:
        name = row.get("name")
        if name not in ARM_NAMES:
            raise StationError(f"Arm name {name!r}: v1 calls arms \"left\" or \"right\" "
                               "(a one-arm station uses either).")
        if name in arms:
            raise StationError(f"Two arms are called {name!r}.")
        for key in ("port", "lerobot_id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise StationError(f"The {name} arm needs a {key} in station.toml.")
        cal = geometry.get("arms", {}).get(name, {})
        pose, limits = cal.get("board_from_base_mm"), cal.get("joint_limits_deg")
        arms[name] = Arm(name, row["port"], row["lerobot_id"],
                         None if pose is None else _matrix(pose, (4, 4), f"The {name} arm's base pose"),
                         None if limits is None else {j: (float(lo), float(hi)) for j, (lo, hi) in limits.items()})

    cameras = {}
    for name, row in hardware.get("cameras", {}).items():
        if not isinstance(row.get("device"), int):
            raise StationError(f"Camera {name!r} needs a device index (a whole number).")
        carrier = row.get("arm")
        if carrier is not None and carrier not in arms:
            raise StationError(f"Camera {name!r} is on the {carrier!r} arm, which isn't listed.")
        if name == TOWER and carrier is not None:
            raise StationError("The tower (overhead) camera is fixed: it can't be on an arm.")
        cal = geometry.get("cameras", {}).get(name, {})
        pose = cal.get("camera_from_board_mm")
        if pose is not None and carrier is not None:
            raise StationError(f"Camera {name!r} rides on an arm, so it has no fixed pose.")
        mount = cal.get("camera_from_flange_mm")
        if mount is not None and carrier is None:
            raise StationError(f"Camera {name!r} is fixed, so it has no mount on an arm.")
        cameras[name] = Camera(name, row["device"], carrier, _lens(cal.get("lens"), f"Camera {name!r}"),
                               None if pose is None else _matrix(pose, (3, 4), f"Camera {name!r}'s pose"),
                               None if mount is None else _matrix(mount, (4, 4), f"Camera {name!r}'s mount"),
                               cal.get("lens_quality"), cal.get("mount_quality"))
    devices = [c.device for c in cameras.values()]
    if len(devices) != len(set(devices)):
        raise StationError("Two cameras share one device index in station.toml.")

    table = None
    if "table" in geometry:
        row = geometry["table"]
        normal = np.asarray(row["normal"], float)
        if normal.shape != (3,) or np.linalg.norm(normal) < 1e-6:
            raise StationError("The table normal must be three numbers, not all zero.")
        table = Table(normal, float(row["offset_mm"]), np.asarray(row["hull_board_mm"], float).reshape(-1, 2))

    return Station(folder, str(hardware.get("name", folder.name)), arms, cameras, table,
                   dict(geometry.get("notes", {})))


def board_from_base(hand: str) -> np.ndarray:
    """Where an arm's base sits: 4 x 4, board from base, mm. Raises with the reason when unknown."""
    s = current()
    arm = s.arms.get(hand)
    if arm is None:
        raise StationError(f"This station has no {hand} arm (it has: {', '.join(s.hands)}).")
    if arm.board_from_base_mm is None:
        raise StationError(f"Where the {hand} arm's base sits is not measured. Run the station calibration (docs/SETUP.md).")
    return np.array(arm.board_from_base_mm, float)


def wrist_mount(hand: str) -> np.ndarray | None:
    """The wrist camera's mount on a hand (4 x 4, camera from flange, mm), or None when the hand has
    no wrist camera or its mount isn't measured."""
    camera = current().wrist_camera(hand)
    return None if camera is None or camera.camera_from_flange_mm is None else np.array(camera.camera_from_flange_mm)
