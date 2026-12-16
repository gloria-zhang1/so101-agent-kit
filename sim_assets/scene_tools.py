"""Helpers for building MuJoCo scenes from the station file: poses, units and camera intrinsics.

Ported from the private station's sim_assets/measured_scene.py. Only the helpers that the twin uses
were kept; the measured book scene itself stayed behind, because it was built from one station's
run archive.
"""
import numpy as np

from perception.cameras import lens_profile

CV_TO_MJ = np.diag([1., -1., -1.])


def _numbers(values):
    return " ".join(f"{v:.12g}" for v in np.asarray(values).ravel())


def _pose(element, rotation, position):
    for key in ("quat", "xyaxes", "axisangle", "euler", "zaxis"):
        element.attrib.pop(key, None)
    element.set("pos", _numbers(position))
    element.set("xyaxes", _numbers(np.r_[rotation[:, 0], rotation[:, 1]]))


def table_plane(table):
    """(a, b, c) with z = a x + b y + c, from the station's table plane (board mm)."""
    n = np.asarray(table.normal, float)
    return -n[0] / n[2], -n[1] / n[2], float(table.offset_mm) / n[2]


def _world_from_board(board_from_bases, plane):
    """Table-aligned, right-handed coordinates: X right, Y ahead, Z up, origin on the table
    between the arms' bases. board_from_bases: {hand: 4 x 4 board-from-base, mm}."""
    a, b, c = plane
    origin = np.mean([np.asarray(T, float)[:3, 3] for T in board_from_bases.values()], axis=0)
    origin[2] = a * origin[0] + b * origin[1] + c
    up = np.array([a, b, -1.])
    up /= np.linalg.norm(up)
    right = np.array([1., 0., 0.]) - up[0] * up
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(up, right), up])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ origin / 1000
    return transform


def _metric(transform_mm):
    transform = np.array(transform_mm, dtype=float, copy=True)
    transform[:3, 3] /= 1000
    return transform


def _intrinsics(camera, role):
    # Preserve calibrated native 640x480 framing when Renderer resizes the
    # output. MuJoCo's principal point uses offsets from the sensor center.
    K, distortion, _ = lens_profile(role)
    camera.set("resolution", "640 480")
    camera.set("sensorsize", ".0064 .0048")
    camera.set("focalpixel", _numbers([K[0, 0], K[1, 1]]))
    camera.set("principalpixel", _numbers([320 - K[0, 2], 240 - K[1, 2]]))
    return dict(camera_matrix_px=K.tolist(), distortion_opencv_not_rendered=distortion.tolist(),
                native_resolution=[640, 480])
