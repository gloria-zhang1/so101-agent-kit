"""The tower camera on the real station: a picture, and a pixel turned into a table point.

Uses the saved tower calibration (lens and pose against the station board) and the
surveyed table plane. A pixel names the visible top of an object; with the object's
height the ray is cut at that height above the table. Board frame: mm, +Z down.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from perception.cameras import StationRays

_RAYS = None


def rays():
    global _RAYS
    if _RAYS is None:
        _RAYS = StationRays()
    return _RAYS


class LiveCamera:
    """A camera the trial recorder owns (eval.recorder): read() returns its newest frame, one taken
    after the call, so a picture after a move shows the moved arm. If the recorder has no frames for
    this camera (it marks it missing), the device itself is opened for the one picture (index)."""

    def __init__(self, path, timeout_s=3.0, index=None):
        self.path, self.timeout_s, self.index = Path(path), timeout_s, index

    def _missing(self):
        return (self.path.parent.parent / "video" / f"{self.path.stem}.missing").exists()

    def read(self):
        asked = time.time()
        deadline = asked + self.timeout_s
        while time.time() < deadline:
            if self.path.exists() and self.path.stat().st_mtime >= asked:
                frame = cv2.imread(str(self.path))
                if frame is not None:
                    return frame
            if self._missing() and self.index is not None:
                break
            time.sleep(0.03)
        if self._missing() and self.index is not None:   # the recorder lost this camera: take it directly
            cam = Tower(self.index)
            try:
                return cam.read()
            finally:
                cam.close()
        frame = cv2.imread(str(self.path)) if self.path.exists() else None
        if frame is None:
            raise RuntimeError(f"No live picture at {self.path}: is the trial recorder running?")
        return frame

    def close(self):
        pass


def camera(name, index):
    """The camera for name: the recorder's live frames while a recorded trial runs (BENCH_LIVE_DIR),
    else the device itself."""
    live = os.environ.get("BENCH_LIVE_DIR")
    if live and (Path(live) / "RUNNING").exists():
        return LiveCamera(Path(live) / f"{name}.jpg", index=index)
    return Tower(index)


class Tower:
    """One open camera; read() returns a fresh frame (the buffer is drained first)."""

    def __init__(self, index, size=(640, 480)):
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        deadline = time.monotonic() + 5
        frame = None
        while time.monotonic() < deadline:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        if frame is None:
            raise RuntimeError(f"Camera {index} gave no picture.")
        for _ in range(10):
            self.cap.read()

    def read(self):
        for _ in range(4):
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("The camera stopped giving pictures.")
        return frame

    def close(self):
        self.cap.release()


def table_point(uv, height_mm=0.0):
    """Board point (mm) where the tower ray through pixel uv meets the plane height_mm above the table."""
    r = rays()
    origin, direction = r.ray("tower", uv)
    normal = np.asarray(r.table_normal, float)
    offset = r.table_offset - height_mm * np.linalg.norm(normal)
    dot = normal @ direction
    if abs(dot) < 0.12:
        raise ValueError("The ray through that pixel grazes the table.")
    depth = (offset - normal @ origin) / dot
    if depth <= 0:
        raise ValueError("That pixel does not look at the table.")
    return origin + depth * direction


def above_table(board_mm, height_mm):
    """The point height_mm straight above a board point (board +Z is down)."""
    normal = np.asarray(rays().table_normal, float)
    return np.asarray(board_mm, float) - height_mm * normal / np.linalg.norm(normal)


def project(points_board_mm):
    return rays().project("tower", np.asarray(points_board_mm, float))


def annotate(image, marks=(), grid=40):
    """A copy with a labelled pixel grid and named marks [(uv, label, bgr)], for choosing pixels."""
    out = image.copy()
    h, w = out.shape[:2]
    for x in range(0, w, grid):
        cv2.line(out, (x, 0), (x, h), (200, 200, 200), 1)
        cv2.putText(out, str(x), (x + 2, 10), cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 0), 1)
    for y in range(0, h, grid):
        cv2.line(out, (0, y), (w, y), (200, 200, 200), 1)
        cv2.putText(out, str(y), (2, y - 2), cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 0), 1)
    for uv, label, colour in marks:
        if uv is None:
            continue
        p = tuple(int(round(v)) for v in uv)
        cv2.circle(out, p, 6, colour, 2)
        cv2.putText(out, label, (p[0] + 8, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    return out


def down():
    """Unit vector pointing down into the table, in the board frame."""
    normal = np.asarray(rays().table_normal, float)
    return normal / np.linalg.norm(normal)


def height_above_table(board_mm):
    """Height (mm) of a board point above the surveyed table plane."""
    r = rays()
    normal = np.asarray(r.table_normal, float)
    return float((r.table_offset - normal @ np.asarray(board_mm, float)) / np.linalg.norm(normal))


def on_table(board_mm):
    """The table point straight below (or above) a board point."""
    p = np.asarray(board_mm, float)
    return p + height_above_table(p) * down()
