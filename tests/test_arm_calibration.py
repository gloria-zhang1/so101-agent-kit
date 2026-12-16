"""Step 3b: one arm's base correction, joint offsets and wrist camera, solved together from board
pictures. Proven first on synthetic views with known errors: the solver must recover them."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from motion import arm_calibration as cal  # noqa: E402
from motion import real_arm  # noqa: E402

K = np.array([[480.0, 0, 320], [0, 480.0, 240], [0, 0, 1]])
D = np.zeros(5)


def _look_along_fingers():
    """tool_from_camera: the camera 55 mm back along the fingers and 35 mm to the side, looking along them."""
    z = real_arm.TIP_DIR / np.linalg.norm(real_arm.TIP_DIR)
    x = np.cross([0, 0, 1.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    X = np.eye(4)
    X[:3, :3] = np.c_[x, y, z]
    X[:3, 3] = -55 * z + 35 * x
    return X


def _synthetic(hand="right", n=20, noise_px=0.3, seed=0):
    rng = np.random.default_rng(seed)
    frames = real_arm.Frames(hand)
    S_from_base0 = np.eye(4)
    S_from_base0[:3, :] = frames.board_from_base[:3, :]
    board_centre_S = frames.board_from_base[:3, :3] @ np.array([0.0, -0.20, 0.0]) * 1000 + frames.board_from_base[:3, 3]
    S_from_board = np.eye(4)
    S_from_board[:3, 3] = board_centre_S + np.array([0, 0, 15.0])      # flat on the table (S +z is down)
    corners = np.array([[x, y, 0.0] for y in np.arange(1, 6) for x in np.arange(1, 8)]) * 28.93
    corners -= corners.mean(axis=0)
    true = np.zeros(cal.N_PARAMS)
    true[0:3] = [0.010, -0.008, 0.012]
    true[3:6] = [4.0, -3.0, 5.0]
    true[6:9] = [2.0, -1.5, 3.0]
    X = _look_along_fingers()
    true[9:12] = cv2.Rodrigues(X[:3, :3])[0].ravel()
    true[12:15] = X[:3, 3]
    views = []
    while len(views) < n:
        height = rng.uniform(140, 230)
        target_S = board_centre_S - height * frames.down_in_board + rng.uniform(-40, 40, 3) * [1, 1, 0]
        try:
            q, _, _ = real_arm.solve_reach(frames.to_base_m(target_S), frames.down, max_tilt_deg=60)
        except real_arm.Unreachable:
            continue
        q = np.asarray(q) + rng.uniform([-6, -5, -5, -12, -40], [6, 5, 5, 12, 40])
        S_from_base, offsets, Xt = cal.unpack(true, S_from_base0)
        S_from_cam = S_from_base @ cal._base_from_tool(q, offsets) @ Xt
        cam_from_board = np.linalg.inv(S_from_cam) @ S_from_board
        in_cam = (cam_from_board[:3, :3] @ corners.T).T + cam_from_board[:3, 3]
        px, _ = cv2.projectPoints(corners, cv2.Rodrigues(cam_from_board[:3, :3])[0], cam_from_board[:3, 3], K, D)
        px = px.reshape(-1, 2)
        seen = (in_cam[:, 2] > 50) & (px[:, 0] > 5) & (px[:, 0] < 635) & (px[:, 1] > 5) & (px[:, 1] < 475)
        if seen.sum() < 10:
            continue
        views.append(dict(q=q.tolist(), ids=np.where(seen)[0], px=px[seen] + rng.normal(0, noise_px, (seen.sum(), 2))))
    start = np.zeros(cal.N_PARAMS)
    start[9:15] = true[9:15] + np.r_[rng.normal(0, 0.05, 3), rng.normal(0, 15, 3)]   # a rough camera guess
    return dict(views=views, S_from_base0=S_from_base0, S_from_board=S_from_board, corners_mm=corners, true=true,
                start=start)


def test_the_solver_recovers_known_offsets_base_and_camera():
    case = _synthetic()
    p, fit = cal.solve(case["views"], S_from_base0=case["S_from_base0"], S_from_board=case["S_from_board"],
                       corners_mm=case["corners_mm"], K=K, D=D, start=case["start"])
    true = case["true"]
    assert fit["rms_px"] < 0.5
    assert np.abs(p[6:9] - true[6:9]).max() < 0.3                     # joint offsets within 0.3 degrees
    assert np.abs(p[3:6] - true[3:6]).max() < 2.0                     # base shift within 2 mm
    assert np.abs(p[12:15] - true[12:15]).max() < 2.0                 # camera position within 2 mm
    out = cal.summary(p, case["S_from_base0"])
    assert set(out["joint_offsets_deg"]) == set(cal.FREE_JOINTS)


def test_the_capture_plan_reaches_varied_poses_above_the_sheet():
    from harness import calibrate_arm
    frames = real_arm.Frames("right")
    centre = frames.board_from_base[:3, :3] @ np.array([0.0, -0.20, 0.0]) * 1000 + frames.board_from_base[:3, 3]
    poses = calibrate_arm.plan("right", centre, n=24)
    assert len(poses) == 24
    flex = [q["wrist_flex"] for q in poses]
    roll = [q["wrist_roll"] for q in poses]
    assert np.ptp(flex) > 15 and np.ptp(roll) > 40          # the wrist is turned and bent both ways
    assert abs(calibrate_arm.PRINTED_SQUARE_MM - 28.93) < 0.01
