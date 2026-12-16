"""The calibration sheet in a camera's picture: where it lies, and how well a lens model fits it.

The sheet is the kit's ChArUco board (perception/charuco.py), printed or shown full-screen on a phone or
tablet, lying flat on the table. One overhead picture of it gives the station's frame (the sheet's own:
x along its rows, y down its columns, +Z into the table), the table plane, and the camera's pose in that
frame. The square size comes from the person (a ruler across five squares): printers often shrink a page
by a few percent, and a screen's size depends on the zoom.

For the twin, `place_on` draws a sheet into a rendered picture at a known pose, so the measurement can be
tested where the truth is known.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from perception import charuco

MIN_CORNERS = 12          # fewer seen corners than this: the sheet isn't seen well enough to measure from
GOOD_RMS_PX = 1.0         # the lens model fits the sheet this well or better: keep it
USABLE_RMS_PX = 2.0       # up to this: usable, with a note; beyond it, measure the lens


@dataclass
class Sighting:
    camera_from_sheet: np.ndarray     # 3 x 4, mm
    rms_px: float                     # reprojection error of the seen corners with the given lens
    corners: int                      # how many inner corners were seen
    corner_px: np.ndarray             # N x 2
    corner_mm: np.ndarray             # N x 3, in the sheet frame
    outline_mm: np.ndarray            # 4 x 2: the sheet's squares, corner to corner, in the sheet frame


def _detector():
    return cv2.aruco.CharucoDetector(charuco.board())


def find(image, square_mm, K, D):
    """The sheet's pose in this picture, or None when too few corners are seen. K, D: the camera's lens."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _, _ = _detector().detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    board = charuco.board()
    obj = board.getChessboardCorners()[ids.ravel()] * float(square_mm)
    px = corners.reshape(-1, 2).astype(float)
    K, D = np.asarray(K, float), np.asarray(D, float)
    ok, rvec, tvec = cv2.solvePnP(obj, px, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, px, K, D, rvec, tvec)
    back = cv2.projectPoints(obj, rvec, tvec, K, D)[0].reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum((back - px) ** 2, axis=1))))
    pose = np.hstack([cv2.Rodrigues(rvec)[0], tvec.reshape(3, 1)])
    w, h = charuco.COLS * float(square_mm), charuco.ROWS * float(square_mm)
    return Sighting(pose, rms, len(ids), px, obj, np.array([[0, 0], [w, 0], [w, h], [0, h]], float))


def lens_verdict(rms_px):
    """good / usable / measure, for a lens model's fit to the flat sheet."""
    return "good" if rms_px <= GOOD_RMS_PX else "usable" if rms_px <= USABLE_RMS_PX else "measure"


def image(px_per_square=100):
    """The sheet as a picture, its squares px_per_square wide, edge to edge (no margin)."""
    size = (charuco.COLS * px_per_square, charuco.ROWS * px_per_square)
    return charuco.board().generateImage(size, marginSize=0, borderBits=1)


def place_on(picture, camera_from_sheet, square_mm, K, px_per_square=100):
    """The picture with the sheet drawn in, lying at camera_from_sheet (3 x 4, mm), as an undistorting
    camera with matrix K sees it (the twin renders without lens distortion)."""
    sheet = image(px_per_square)
    h, w = sheet.shape[:2]
    to_mm = float(square_mm) / px_per_square
    corners_px = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    corners_mm = np.c_[corners_px * to_mm, np.zeros(4)]
    P = np.asarray(K, float) @ np.asarray(camera_from_sheet, float)
    seen = (P @ np.c_[corners_mm, np.ones(4)].T).T
    seen = seen[:, :2] / seen[:, 2:]
    H = cv2.getPerspectiveTransform(corners_px.astype(np.float32), seen.astype(np.float32))
    out = picture.copy()
    size = (picture.shape[1], picture.shape[0])
    warped = cv2.warpPerspective(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), H, size, flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, size, flags=cv2.INTER_NEAREST) > 0
    out[mask] = warped[mask]
    return out
