"""Step 3b on the real arms: capture one arm's views of the ChArUco sheet lying flat on the table, then
solve its base correction, joint offsets and wrist camera together (motion.arm_calibration).
It refines a station that is already measured: lenses come from the station file.

The sheet is the project's camera-calibration sheet (calibration/so101-charuco-letter.pdf), printed
at 100% (28.93 mm squares) or shown on a phone (give --square-mm). It is calibration only, never a
marker on an object.

  PY=python   # an environment with LeRobot
  $PY -m harness.calibrate_arm capture --hand right            # moves the arm: about 2 minutes, then folds
  $PY -m harness.calibrate_arm solve runs/real/<time>-real-run --hand right

solve writes calibration-result.json next to the run, with status "proposed". Nothing changes how
the arm moves until the arms' owner approves applying it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from motion import arm_calibration as cal
from motion import real_arm
from perception import tower

ROOT = Path(__file__).resolve().parents[1]
PRINTED_SQUARE_MM = 82.0 * 25.4 / 72.0        # the sheet's 82-point squares at 100%: 28.93 mm


def _board():
    from perception.charuco import board
    return board()


def lens(camera):
    """(camera matrix, distortion, how far it can be trusted) for a camera, from the station file."""
    from world import station as stations
    found = stations.current().cameras.get(camera)
    if found is None or found.lens is None:
        raise SystemExit(f"The station has no measured lens for {camera!r} (calibration.json). Measure it first.")
    return found.lens.camera_matrix_px, found.lens.distortion_opencv, found.lens_quality or "unknown"


def detect(image, upscale=1):
    """ChArUco corner ids and pixels (None when fewer than 6 corners are found)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if upscale > 1:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(_board()).detectBoard(gray)
    if ids is None or len(ids) < 6:
        return None
    return ids.ravel(), corners.reshape(-1, 2) / upscale


def corners_mm(square_mm):
    return _board().getChessboardCorners().astype(float) * square_mm


def board_in_station(image, square_mm):
    """S_from_board from the tower's picture, or None when the tower cannot read the sheet."""
    found = None
    for up in (1, 2, 3):
        found = detect(image, up)
        if found is not None:
            break
    if found is None:
        return None
    ids, px = found
    K, D, _ = lens("tower")
    ok, rvec, tvec = cv2.solvePnP(corners_mm(square_mm)[ids], px, K, D)
    if not ok:
        return None
    cam_from_board = np.eye(4)
    cam_from_board[:3, :3], cam_from_board[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    cam_from_S = np.eye(4)
    cam_from_S[:3, :] = tower.rays().tower
    return np.linalg.inv(cam_from_S) @ cam_from_board


def plan(hand, centre_S, n=24, seed=0):
    """Joint targets around hovers above the sheet: heights 130-230 mm, sideways jitter, and the wrist
    turned and bent both ways, so all three rotation directions are excited."""
    rng = np.random.default_rng(seed)
    frames = real_arm.Frames(hand)
    poses = []
    tries = 0
    while len(poses) < n and tries < 400:
        tries += 1
        target = (np.asarray(centre_S, float) - rng.uniform(130, 230) * frames.down_in_board
                  + np.r_[rng.uniform(-50, 50, 2), 0.0])
        try:
            q, _, _ = real_arm.solve_reach(frames.to_base_m(target), frames.down, max_tilt_deg=60)
        except real_arm.Unreachable:
            continue
        q = np.asarray(q) + rng.uniform([-6, -5, -5, -15, -40], [6, 5, 5, 15, 40])
        poses.append({j: round(float(v), 1) for j, v in zip(real_arm.ARM, q)})
    return poses


def capture(args):
    from harness import real_bench
    cam = tower.camera("tower", real_bench.camera_devices()["tower"])
    try:
        image = cam.read()
    finally:
        cam.close()
    S_from_board = board_in_station(image, args.square_mm)
    if S_from_board is not None:
        centre = (S_from_board @ np.r_[corners_mm(args.square_mm).mean(axis=0), 1.0])[:3]
        print(f"tower sees the sheet; its centre is at {np.round(centre, 1).tolist()} (station mm)")
    elif args.px:
        centre = tower.table_point(args.px, 0.0)
        print("tower cannot read the sheet: the board's pose will be solved too (base correction left out)")
    else:
        raise SystemExit("The tower cannot read the sheet. Give --px U V: a pixel at the sheet's centre.")
    poses = plan(args.hand, centre, args.poses, args.seed)
    calls = [dict(skill="hover", hand=args.hand, xyz_mm=np.round(centre, 1).tolist(), above_mm=200, transit=True)]
    for k, q in enumerate(poses):
        calls += [dict(skill="joints", hand=args.hand, targets=q), dict(skill="photo", hand=args.hand, name=f"cal{k:02d}"),
                  dict(skill="sense", hand=args.hand)]
    calls.append(dict(skill="fold", hand=args.hand))
    log = real_bench.main(["run", "--hand", args.hand, "--calls", json.dumps(calls)])
    photos = [e["result"]["measurements"]["photos"] for e in log if e.get("call", {}).get("skill") == "photo"]
    folder = Path(next(iter(photos[0].values()))).parent if photos else None
    if folder:
        cv2.imwrite(str(folder / "tower-sheet.jpg"), image)
        (folder / "calib.json").write_text(json.dumps(dict(
            hand=args.hand, square_mm=args.square_mm, centre_S=np.round(centre, 2).tolist(),
            S_from_board=None if S_from_board is None else S_from_board.tolist(), poses=poses), indent=1))
        print(f"captured {len(photos)} views in {folder}; now: harness.calibrate_arm solve {folder} --hand {args.hand}")
    return folder


def load_views(folder, hand, square_mm, K, D):
    log = json.loads((Path(folder) / "log.json").read_text())["log"]
    entries = [e for e in log if e.get("call", {}).get("skill") in ("photo", "sense")]
    views = []
    for photo, sense in zip(entries[0::2], entries[1::2]):
        image = cv2.imread(photo["result"]["measurements"]["photos"][f"{hand}_wrist"])
        found = detect(image)
        if found is None:
            continue
        ids, px = found
        q = sense["result"]["measurements"]["joints"]
        views.append(dict(q=[q[j] for j in real_arm.ARM], ids=ids, px=px, name=photo["call"].get("name")))
    return views


def best_square(folder, hand, info, sizes=None):
    """The square size (mm) whose tower pose and corners fit the wrist views best. A printer may scale the
    sheet; the arm's own metric motion tells the sizes apart (each size changes where the tower puts the
    sheet and how big it is)."""
    sizes = np.arange(27.0, 29.21, 0.2) if sizes is None else sizes
    image = cv2.imread(str(Path(folder) / "tower-sheet.jpg"))
    scores = []
    for size in sizes:
        S_from_board = board_in_station(image, size)
        if S_from_board is None:
            continue
        trial = dict(info, square_mm=float(size), S_from_board=S_from_board.tolist())
        result = solve_folder(folder, hand, info=trial, quick=True)
        scores.append((result["fit"]["rms_px"], float(size)))
    return min(scores)[1], scores


def solve_folder(folder, hand, info=None, quick=False, square="given"):
    folder = Path(folder)
    info = info or json.loads((folder / "calib.json").read_text())
    if square == "auto" and info["S_from_board"] is not None:
        size, scores = best_square(folder, hand, info)
        image = cv2.imread(str(folder / "tower-sheet.jpg"))
        info = dict(info, square_mm=size, S_from_board=board_in_station(image, size).tolist(),
                    square_scores=[(round(r, 3), round(s_, 2)) for r, s_ in scores])
        print(f"square size chosen by fit: {size:.2f} mm")
    K, D, lens_status = lens(f"{hand}_wrist")
    square = info["square_mm"]
    corners = corners_mm(square)
    views = load_views(folder, hand, square, K, D)
    if len(views) < 8:
        raise SystemExit(f"Only {len(views)} wrist views show the sheet; at least 8 are needed.")
    frames = real_arm.Frames(hand)
    S_from_base0 = np.eye(4)
    S_from_base0[:3, :] = frames.board_from_base[:3, :]
    free_board = info["S_from_board"] is None
    start = cal.hand_eye_start(views, S_from_base0, None, corners, K, D)
    if free_board:                                    # a first board pose: the nominal chain and the first view
        _, _, X = cal.unpack(start, S_from_base0)
        ok, rvec, tvec = cv2.solvePnP(corners[views[0]["ids"]], views[0]["px"], K, D)
        cam_from_board = np.eye(4)
        cam_from_board[:3, :3], cam_from_board[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
        S_from_board = S_from_base0 @ cal._base_from_tool(views[0]["q"], np.zeros(3)) @ X @ cam_from_board
    else:
        S_from_board = np.asarray(info["S_from_board"], float)
    # Joint zero errors on these arms are a few degrees; a looser prior let the phone-board run of
    # 2026-12-13 (board pose free) trade a 19-degree shoulder offset against the board's position.
    prior = np.r_[[0.05] * 3, [30.0] * 3, [3.0] * len(cal.FREE_JOINTS), [np.inf] * 6]
    kw = dict(S_from_base0=S_from_base0, S_from_board=S_from_board, corners_mm=corners, K=K, D=D, prior=prior,
              free_board=free_board)
    p, fit = cal.solve(views, start=start, **kw)
    if quick:
        return dict(fit=fit)
    loo = []
    for k in range(len(views)):
        pk, _ = cal.solve(views[:k] + views[k + 1:], start=p, **kw)
        loo.append((float(np.abs(pk[6:9] - p[6:9]).max()), float(np.linalg.norm(pk[12:15] - p[12:15])),
                    float(np.linalg.norm(pk[3:6] - p[3:6]))))
    loo = np.array(loo)
    shift = cal.fingertip_shift_mm(p, S_from_base0, [v["q"] for v in views], free_board)
    accepted = fit["rms_px"] <= 1.5 and loo[:, 0].max() <= 0.5 and loo[:, 1].max() <= 3.0
    result = dict(status="proposed" if accepted else "rejected", hand=hand, free_board=free_board,
                  square_mm=round(float(square), 2), square_scores=info.get("square_scores"),
                  wrist_lens=lens_status, fit=fit, **cal.summary(p, S_from_base0, free_board),
                  leave_one_out=dict(joint_offsets_deg=round(float(loo[:, 0].max()), 3),
                                     camera_mm=round(float(loo[:, 1].max()), 2), base_mm=round(float(loo[:, 2].max()), 2)),
                  fingertip_shift_mm=dict(mean=round(float(np.mean(shift)), 1), max=round(float(np.max(shift)), 1)),
                  params=p.tolist(), views=[v["name"] for v in views])
    (folder / "calibration-result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("params", "views", "tool_from_camera_mm")}, indent=1))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture", help="move one arm through views of the sheet, then fold it")
    c.add_argument("--hand", choices=("left", "right"), required=True)
    c.add_argument("--square-mm", type=float, default=PRINTED_SQUARE_MM, help="28.93 printed at 100%%; measure a phone")
    c.add_argument("--poses", type=int, default=24)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--px", type=float, nargs=2, help="the sheet's centre in the tower picture, if the tower cannot read it")
    s = sub.add_parser("solve", help="solve a captured run")
    s.add_argument("folder")
    s.add_argument("--hand", choices=("left", "right"), required=True)
    s.add_argument("--square", choices=("given", "auto"), default="auto",
                   help="auto: pick the square size (27.0-29.2 mm) that fits best; given: the one used at capture")
    args = p.parse_args(argv)
    return capture(args) if args.command == "capture" else solve_folder(args.folder, args.hand, square=args.square)


if __name__ == "__main__":
    main()
