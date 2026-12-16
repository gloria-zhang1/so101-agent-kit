"""Where an arm's base sits on the calibration sheet, and where its wrist camera sits on its hand, from the
wrist camera's pictures of the sheet (world layer: the station's geometry).

The arm holds its hand at a dozen or more spots above the sheet, each with a different height, pan and
wrist roll. At each spot the wrist camera sees the sheet's corners, which give the camera's pose on the
sheet, and the joint readings give the hand's pose on the base. The two unknowns, sheet_from_base and
hand_from_camera, are found together: first by OpenCV's robot-world/hand-eye solution
(calibrateRobotWorldHandEye), then by fitting every seen corner's pixel directly.

Why the wrist camera, not the overhead one: from overhead the hand only hides a patch of the sheet, and
a patch 30 cm from the base pins the base's heading poorly (in the twin, 10 to 30 mm off). The wrist
camera sees every corner sharply from each spot: in the twin, bases came within a few millimetres.

Accuracy on real arms is bounded by the arm itself: an SO-101's joint readings put its hand about 8 mm
from where its kinematics say.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from motion import body


@dataclass
class View:
    """One spot: the hand (gripper link) in the base frame (4 x 4, mm), and what the wrist camera saw."""
    base_from_hand: np.ndarray
    corner_px: np.ndarray        # N x 2
    corner_mm: np.ndarray        # N x 3, on the sheet
    camera_from_sheet: np.ndarray  # 3 x 4, mm, from this view alone


def hand_pose(q_deg, gripper=None):
    """The gripper link's frame in the arm's base frame (4 x 4, mm) at five joint angles."""
    pos, rot = body.link_frames(q_deg, gripper)["gripper"]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rot, pos * 1000
    return T


def _T(rvec, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = t
    return T


def _vec(T):
    return np.r_[cv2.Rodrigues(np.asarray(T[:3, :3], float))[0].ravel(), T[:3, 3]]


def _angle(A, B):
    dR = A[:3, :3] @ B[:3, :3].T
    return math.degrees(math.acos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))


def first_guess(views):
    """sheet_from_base and hand_from_camera (4 x 4, mm) from OpenCV's robot-world/hand-eye solution."""
    R_w2c = [v.camera_from_sheet[:, :3] for v in views]
    t_w2c = [v.camera_from_sheet[:, 3] for v in views]
    R_b2g = [v.base_from_hand[:3, :3].T for v in views]
    t_b2g = [-v.base_from_hand[:3, :3].T @ v.base_from_hand[:3, 3] for v in views]
    R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(R_w2c, t_w2c, R_b2g, t_b2g)
    sheet_from_base = np.eye(4)
    sheet_from_base[:3, :3], sheet_from_base[:3, 3] = R_b2w, t_b2w.ravel()
    camera_from_hand = np.eye(4)
    camera_from_hand[:3, :3], camera_from_hand[:3, 3] = R_g2c, t_g2c.ravel()
    return sheet_from_base, np.linalg.inv(camera_from_hand)


def _residuals(p, views, K, D):
    sheet_from_base, hand_from_camera = _T(p[:3], p[3:6]), _T(p[6:9], p[9:12])
    out = []
    for v in views:
        camera_from_sheet = np.linalg.inv(sheet_from_base @ v.base_from_hand @ hand_from_camera)
        uv = cv2.projectPoints(v.corner_mm, cv2.Rodrigues(camera_from_sheet[:3, :3])[0], camera_from_sheet[:3, 3], K, D)[0]
        out.append((uv.reshape(-1, 2) - v.corner_px).ravel())
    return np.concatenate(out)


def solve(views, K, D, iterations=30):
    """sheet_from_base and hand_from_camera (4 x 4, mm), with the corners' rms reprojection error (px) and
    the base's spread when each view is left out in turn (mm, deg: how firmly the views pin it)."""
    if len(views) < 6:
        raise ValueError(f"The wrist camera saw the sheet from only {len(views)} spots; 6 or more are needed.")
    K, D = np.asarray(K, float), np.asarray(D, float)

    def fit(vs, start):
        p = start.copy()
        lam = 1e-3
        r = _residuals(p, vs, K, D)
        cost = float(r @ r)
        steps = np.r_[np.full(3, 1e-4), np.full(3, 0.05), np.full(3, 1e-4), np.full(3, 0.05)]
        for _ in range(iterations):
            J = np.empty((len(r), 12))
            for i in range(12):
                d = np.zeros(12)
                d[i] = steps[i]
                J[:, i] = (_residuals(p + d, vs, K, D) - _residuals(p - d, vs, K, D)) / (2 * steps[i])
            A, g = J.T @ J, J.T @ r
            for _ in range(10):
                delta = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
                trial = _residuals(p + delta, vs, K, D)
                if trial @ trial < cost:
                    p, r, cost = p + delta, trial, float(trial @ trial)
                    lam = max(lam / 3, 1e-7)
                    break
                lam *= 4
            else:
                break
            if np.abs(delta).max() < 1e-6:
                break
        return p, math.sqrt(cost / (len(r) / 2))

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):   # macOS Accelerate's spurious matmul flags
        return _solve(views, K, D, fit)


def _solve(views, K, D, fit):
    sheet_from_base, hand_from_camera = first_guess(views)
    p, rms = fit(views, np.r_[_vec(sheet_from_base), _vec(hand_from_camera)])
    if not np.isfinite(rms):
        raise ValueError("The hand-eye fit did not settle: the spots may be too alike. Nothing was saved.")
    best = _T(p[:3], p[3:6])
    spread_mm, spread_deg = 0.0, 0.0
    for k in range(len(views)):
        q, _ = fit([v for i, v in enumerate(views) if i != k], p)
        other = _T(q[:3], q[3:6])
        spread_mm = max(spread_mm, float(np.linalg.norm(other[:3, 3] - best[:3, 3])))
        spread_deg = max(spread_deg, _angle(other, best))
    return best, _T(p[6:9], p[9:12]), rms, spread_mm, spread_deg
