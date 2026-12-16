"""One arm's joint offsets and wrist camera, solved together from pictures of a fixed board (motion
layer, step 3b).

Why together: on 2026-12-13 a wrist hand-eye fit alone put a fixed board up to 57 mm apart from pose to
pose. The arm's own pose-dependent error (about +-10 mm at the fingertips, step 3) went straight into
it. Each needs the other.

The chain, in the station board frame S (mm) the tower and the skills use:

    S_from_camera_i = S_from_base . base_from_tool(q_i + offsets) . tool_from_camera

- S_from_base starts at the saved arm calibration and gets a small correction (3 rotations, 3 mm).
- offsets: shoulder_lift, elbow_flex and wrist_flex (degrees). Shoulder pan is not separable from
  turning the base, and wrist roll is not separable from turning the camera on the hand, so both
  are left in those.
- tool_from_camera: where the wrist camera sits on the hand.

Observations:
- the tower's picture of the board fixes S_from_board (the tower is the station's reference);
- the wrist camera's pictures of the same board from many poses (corner pixels);
- each pose's joint readings.

The fit minimises the corner reprojection error, with Levenberg-Marquardt in NumPy. Writing a
result into the arm's working calibration needs the owner's approval.
"""
from __future__ import annotations

import numpy as np
import cv2

from motion import real_arm

FREE_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
N_PARAMS = 6 + len(FREE_JOINTS) + 6


def _se3(rvec, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = t
    return T


def _base_from_tool(q_deg, offsets):
    q = dict(zip(real_arm.ARM, q_deg))
    for name, d in zip(FREE_JOINTS, offsets):
        q[name] += d
    pos, rot = real_arm.tool_frame([q[j] for j in real_arm.ARM])
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = pos * 1000.0
    return T


def unpack(p, S_from_base0, free_board=False):
    """(S_from_base, offsets_deg, tool_from_camera) from a parameter vector. With free_board the first six
    parameters move the board instead of the base (when the tower could not see the board)."""
    S_from_base = S_from_base0 if free_board else S_from_base0 @ _se3(p[0:3], p[3:6])
    offsets = p[6:6 + len(FREE_JOINTS)]
    k = 6 + len(FREE_JOINTS)
    return S_from_base, offsets, _se3(p[k:k + 3], p[k + 3:k + 6])


def predict(p, S_from_base0, S_from_board, views, corners_mm, K, D, free_board=False):
    """Predicted pixels of every observed corner, in the order the views list them."""
    S_from_base, offsets, X = unpack(p, S_from_base0, free_board)
    if free_board:
        S_from_board = S_from_board @ _se3(p[0:3], p[3:6])
    out = []
    for view in views:
        S_from_cam = S_from_base @ _base_from_tool(view["q"], offsets) @ X
        cam_from_board = np.linalg.inv(S_from_cam) @ S_from_board
        rvec = cv2.Rodrigues(cam_from_board[:3, :3])[0]
        pts, _ = cv2.projectPoints(corners_mm[view["ids"]], rvec, cam_from_board[:3, 3], K, D)
        out.append(pts.reshape(-1, 2))
    return np.vstack(out)


def touch_heights(p, S_from_base0, touches, height_of, free_board=False):
    """Height above the table (mm) of the tool point at each touch, by the chain p describes."""
    S_from_base, offsets, _ = unpack(p, S_from_base0, free_board)
    return np.array([height_of((S_from_base @ _base_from_tool(t["q"], offsets))[:3, 3]) for t in touches])


def solve(views, *, S_from_base0, S_from_board, corners_mm, K, D, start=None, iterations=60, prior=None,
          free_board=False, touches=None, height_of=None, touch_sigma_mm=2.0):
    """Levenberg-Marquardt over N_PARAMS parameters. views: [{q: 5 joint degrees, ids: corner ids,
    px: their pixels}]. prior: per-parameter standard deviations that keep weakly seen parameters near
    their start. Returns the parameters and fit statistics."""
    observed = np.vstack([v["px"] for v in views])
    n = N_PARAMS + (1 if touches else 0)             # with touches: one more, the fingertip below the tool point
    p = np.zeros(n) if start is None else np.r_[np.asarray(start, float), [0.0] * (n - len(start))][:n].copy()
    if touches and (start is None or len(start) < n):
        p[-1] = float(np.mean(touch_heights(p, S_from_base0, touches, height_of, free_board)))
    p0 = p.copy()
    prior = np.full(n, np.inf) if prior is None else np.r_[np.asarray(prior, float), [np.inf] * (n - len(prior))][:n]

    def residual(x):
        r = (predict(x, S_from_base0, S_from_board, views, corners_mm, K, D, free_board) - observed).ravel()
        if touches:                                  # every touch is on the table: equal heights, up to the tip length
            r = np.r_[r, (touch_heights(x, S_from_base0, touches, height_of, free_board) - x[-1]) / touch_sigma_mm]
        finite = np.isfinite(prior)
        return np.concatenate([r, (x - p0)[finite] / prior[finite]])

    lam = 1e-2
    r = residual(p)
    cost = float(np.sum(r * r))
    for _ in range(iterations):
        J = np.empty((len(r), n))
        for k in range(n):
            step = 1e-4 if k in (0, 1, 2) or 6 + len(FREE_JOINTS) <= k < 9 + len(FREE_JOINTS) else 1e-3
            dp = np.zeros(n)
            dp[k] = step
            J[:, k] = (residual(p + dp) - r) / step
        A, g = np.einsum("ij,ik->jk", J, J), np.einsum("ij,i->j", J, r)   # not BLAS: spurious FP warnings on macOS
        improved = False
        for _ in range(8):
            delta = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            trial = p + delta
            r_trial = residual(trial)
            c_trial = float(np.sum(r_trial * r_trial))
            if c_trial < cost:
                p, r, cost, lam, improved = trial, r_trial, c_trial, max(lam / 3, 1e-7), True
                break
            lam *= 4
        if not improved or np.linalg.norm(delta) < 1e-7:
            break
    pixels = (predict(p, S_from_base0, S_from_board, views, corners_mm, K, D, free_board) - observed)
    per_corner = np.linalg.norm(pixels, axis=1)
    fit = dict(rms_px=float(np.sqrt(np.mean(per_corner ** 2))), worst_px=float(per_corner.max()),
               corners=int(len(per_corner)), views=len(views))
    if touches:
        h = touch_heights(p, S_from_base0, touches, height_of, free_board) - p[-1]
        fit.update(touches=len(touches), touch_rms_mm=float(np.sqrt(np.mean(h ** 2))), tip_below_tool_mm=float(p[-1]))
    return p, fit


def hand_eye_start(views, S_from_base0, S_from_board, corners_mm, K, D):
    """A starting camera pose from the classic hand-eye solution with the nominal arm (cv2, Park)."""
    tools, cams = [], []
    for view in views:
        ok, rvec, tvec = cv2.solvePnP(corners_mm[view["ids"]], view["px"], K, D)
        if not ok:
            continue
        tools.append(_base_from_tool(view["q"], np.zeros(len(FREE_JOINTS))))
        cams.append((cv2.Rodrigues(rvec)[0], tvec.ravel()))
    R, t = cv2.calibrateHandEye([T[:3, :3] for T in tools], [T[:3, 3] for T in tools],
                                [c[0] for c in cams], [c[1] for c in cams], method=cv2.CALIB_HAND_EYE_PARK)
    p = np.zeros(N_PARAMS)
    k = 6 + len(FREE_JOINTS)
    p[k:k + 3], p[k + 3:k + 6] = cv2.Rodrigues(R)[0].ravel(), np.asarray(t).ravel()
    return p


def fingertip_shift_mm(p, S_from_base0, q_list, free_board=False):
    """How far the corrected chain moves the fingertip (tool point) from the nominal one, per pose."""
    S_from_base, offsets, _ = unpack(p, S_from_base0, free_board)
    out = []
    for q in q_list:
        nominal = S_from_base0 @ _base_from_tool(q, np.zeros(len(FREE_JOINTS)))
        fixed = S_from_base @ _base_from_tool(q, offsets)
        out.append(float(np.linalg.norm(fixed[:3, 3] - nominal[:3, 3])))
    return out


def summary(p, S_from_base0, free_board=False):
    S_from_base, offsets, X = unpack(p, S_from_base0, free_board)
    correction = np.linalg.inv(S_from_base0) @ S_from_base
    return dict(base_shift_mm=np.round(correction[:3, 3], 2).tolist(),
                base_turn_deg=0.0 if free_board else round(float(np.degrees(np.linalg.norm(p[0:3]))), 3),
                joint_offsets_deg={name: round(float(d), 3) for name, d in zip(FREE_JOINTS, offsets)},
                tool_from_camera_mm=np.round(X, 4).tolist())
