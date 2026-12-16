"""Camera geometry from the station file: lens models, viewing rays, table points, projection.

Ported from the private station's legacy `station_gaze` (StationRays, lens_profile). The maths is
unchanged; the numbers now come from the station folder (world/station.py) instead of the
station's run archive. A metric answer needs a measured pose and a depth constraint: the tower's
pose is fixed and measured, and a wrist camera's pose must be supplied by the caller.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from world import station as stations


def _station():
    return stations.current()


def _points(uv, camera="tower"):
    lens = _lens(camera)
    a = np.asarray(uv, dtype=float)
    if a.shape == (2,):
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != 2 or not len(a) or not np.isfinite(a).all() or np.any(a < 0) \
            or np.any(a >= lens.image_size):
        raise ValueError("Expected finite native-image pixel coordinates.")
    return a


def _lens(camera):
    cam = _station().cameras.get(camera)
    if cam is None:
        raise ValueError(f"This station has no camera called {camera!r}.")
    if cam.lens is None:
        raise ValueError(f"The {camera} camera's lens is not calibrated. Run setup's lens calibration.")
    return cam.lens


@lru_cache(maxsize=8)
def _profile(folder, camera):
    lens = _lens(camera)
    return lens.camera_matrix_px, lens.distortion_opencv, np.float32(lens.region_px).reshape(-1, 1, 2)


def lens_profile(camera):
    """(camera matrix, OpenCV distortion, pixel region the lens model covers) for a station camera."""
    return _profile(str(_station().folder), camera)


def _inverse_pixel(uv, camera):
    K, D, hull = lens_profile(camera)
    if cv2.pointPolygonTest(hull, tuple(map(float, uv)), False) < 0:
        return None
    xy = cv2.undistortPointsIter(np.float64(uv).reshape(1, 1, 2), K, D, None, None,
                                 (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-12))[0, 0]
    return np.r_[xy, 1.]


def measurement_domains():
    """Each calibrated camera's measured part of the picture, as pixel polygons."""
    regions = {}
    for name, cam in _station().cameras.items():
        if cam.lens is None:
            continue
        hull = lens_profile(name)[2]
        # Simplifying a convex hull joins existing vertices, so each new edge stays inside it.
        vertices = cv2.approxPolyDP(hull, 3., True).reshape(-1, 2)
        regions[name] = vertices.astype(float).round(2).tolist()
    return regions


class StationRays:
    """Convert observations to metric coordinates only with a measured pose and depth constraint."""

    def __init__(self, station=None):
        s = station or _station()
        problems = s.problems(real=False) + s.geometry_problems()
        if problems:
            raise ValueError(" ".join(problems))
        self.station = s
        self.tower = np.array(s.tower.camera_from_board_mm, float)[:3].copy()
        self.table_hull = np.float32(s.table.hull_board_mm).reshape(-1, 1, 2)
        self.table_normal = np.array(s.table.normal, float)
        self.table_offset = float(s.table.offset_mm)

    def _pose(self, camera, measured_pose):
        if camera == stations.TOWER:
            return self.tower
        cam = self.station.cameras.get(camera)
        if cam is None or cam.arm is None:
            raise ValueError("Unknown camera.")
        a = np.asarray(measured_pose, dtype=float)
        if (a.shape != (3, 4) or not np.isfinite(a).all() or np.linalg.det(a[:, :3]) < .998 or
                np.max(abs(a[:, :3] @ a[:, :3].T - np.eye(3))) > .005):
            raise ValueError("An observed metric camera pose is required.")
        return a

    def ray(self, camera, uv, measured_pose=None):
        p = _points(uv, camera)
        if len(p) != 1:
            raise ValueError("Provide a single observed point per ray.")
        v = _inverse_pixel(p[0], camera)
        if v is None:
            raise ValueError("The point is outside the calibrated optical region.")
        W = self._pose(camera, measured_pose)
        origin = -W[:, :3].T @ W[:, 3]
        direction = W[:, :3].T @ v
        return origin, direction / np.linalg.norm(direction)

    def table_point(self, camera, uv, measured_pose=None):
        """Use only for a feature explicitly identified on the bare surveyed table."""
        o, d = self.ray(camera, uv, measured_pose)
        dot = self.table_normal @ d
        if abs(dot) < .12:
            raise ValueError("The viewing ray grazes the support plane.")
        depth = (self.table_offset - self.table_normal @ o) / dot
        world = o + depth * d
        if depth <= 0 or cv2.pointPolygonTest(self.table_hull, tuple(map(float, world[:2])), False) < 0:
            raise ValueError("Point falls outside the measured support patch.")
        return world.tolist()

    def triangulate(self, first, second):
        """Each synchronized matching observation is (camera, native_uv, metric_pose)."""
        a, d = self.ray(*first)
        b, e = self.ray(*second)
        if abs(d @ e) > np.cos(np.radians(6)):
            raise ValueError("The two views provide too little parallax.")
        depths = np.linalg.lstsq(np.c_[d, -e], b - a, rcond=None)[0]
        left, right = a + depths[0] * d, b + depths[1] * e
        disagreement = float(np.linalg.norm(left - right))
        if np.min(depths) <= 0 or disagreement > 4:
            raise ValueError("The measured rays do not define a common target.")
        return dict(board_mm=((left + right) / 2).tolist(), ray_disagreement_mm=disagreement)

    def project(self, camera, points, measured_pose=None):
        W = self._pose(camera, measured_pose)
        K, D, hull = lens_profile(camera)
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        uv = cv2.projectPoints(pts, cv2.Rodrigues(W[:, :3])[0], W[:, 3], K, D)[0][:, 0]
        out = []
        for xyz, p in zip(pts, uv):
            cam = W[:, :3] @ xyz + W[:, 3]
            r = _inverse_pixel(p, camera) if np.isfinite(p).all() else None
            out.append(p.tolist() if cam[2] > 0 and r is not None and np.linalg.norm(cam / cam[2] - r) < 1e-4
                       else None)
        return out
