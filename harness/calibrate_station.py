"""`./so101 calibrate`: measure a station with one calibration sheet.

The sheet is the kit's ChArUco board, printed or shown full-screen on a phone or tablet, lying flat on the
table in front of the arms, where both reach and the overhead camera sees it. It stays put for every step.

  ./so101 calibrate sheet --square-mm 27.4   the overhead camera's picture of the sheet: the station's frame,
                                             the table, and the overhead camera's pose; checks its lens
  ./so101 calibrate arm --hand left          the arm holds its hand over the sheet at about 30 spots while its
  ./so101 calibrate arm --hand right         wrist camera looks down: where its base and wrist camera sit
  ./so101 calibrate save                     shows the results, and writes calibration.json if you agree
  ./so101 calibrate status                   what is measured so far

Measure the square size with a ruler across five squares (printers often shrink a page by a few percent).
Each step saves its result in the station's measure/ folder; a step can be done again on its own.

The arm step moves the arm, one arm at a time, the other folded, slowly, its hand 150-200 mm above its own
base. It works on a station whose geometry isn't measured yet (that is what it measures), so it uses only
each motor's own calibration, joint moves planned in the arm's own frame, and no keep-out from the
unmeasured geometry. It needs a wrist camera on the arm.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from harness import hello
from motion import real_arm
from perception import sheet
from world import hand_eye, station as stations

ROOT = Path(__file__).resolve().parents[1]
TWIN_STATE = ROOT / "runs" / "real" / "twin-calibrate"
TWIN_SQUARE_MM = 27.4                          # the twin's printed sheet (a printer shrank it a little)
TWIN_SHEET = dict(id="sheet", shape="sheet", board_mm=[-80, -120], yaw_deg=4, square_mm=TWIN_SQUARE_MM)

# SAFETY VALUES, the owner's approval 2026-12-16 (chat, "Approve the limits"): the measuring spots, in each arm's own
# frame (tool point: forward from the base, base turn, height above the base's underside, wrist roll), the
# fingers within SPOT_TILT_DEG of pointing down, at SPEED_DEG_S, one arm at a time, the other folded.
SPOT_FORWARD_MM = (180.0, 230.0, 280.0)
SPOT_PAN_DEG = (-30.0, -10.0, 10.0, 30.0)
SPOT_HEIGHT_ROLL = ((150.0, -30.0), (200.0, 20.0), (170.0, 50.0))
SPOT_TILT_DEG = 45.0
SPEED_DEG_S = 30.0
APPROVED_FOR_REAL_ARMS = True      # their first real run is supervised (AGENTS.md: first contact with a new skill)

MIN_VIEWS = 8


class Refused(Exception):
    """Nothing moved, and nothing was written."""


_TWIN = {"on": False}


def measure_folder():
    """station/measure/ for the real station; the twin's own folder when practising in the twin."""
    folder = (TWIN_STATE if _TWIN["on"] else stations.current().folder) / "measure"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _twin_truth(station, hand, camera_from_sheet, sheet_from_base):
    """Twin only: how far the measured base is from where the twin really has it, as the overhead camera
    sees both (mm, deg)."""
    twin = station.twin
    cam = twin.model.camera("tower").id
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = twin.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1, -1, -1])
    world_from_camera[:3, 3] = twin.data.cam_xpos[cam] * 1000
    world_from_board = np.array(twin.world_from_board)
    world_from_board[:3, 3] *= 1000
    true = np.linalg.inv(world_from_camera) @ world_from_board @ stations.board_from_base(hand)
    found = np.r_[np.asarray(camera_from_sheet, float), [[0, 0, 0, 1]]] @ sheet_from_base
    return float(np.linalg.norm(found[:3, 3] - true[:3, 3])), hand_eye._angle(found, true)


def _save(name, data):
    path = measure_folder() / name
    path.write_text(json.dumps(data, indent=1, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
    return path


def _load(name):
    path = measure_folder() / name
    return json.loads(path.read_text()) if path.exists() else None


def _lens(name, twin):
    """(K, D) for a camera: the station file's lens; the twin renders without lens distortion."""
    lens = stations.current().cameras[name].lens
    if lens is None:
        raise Refused(f"The {name} camera has no lens model in calibration.json.")
    K = np.asarray(lens.camera_matrix_px, float)
    return K, np.zeros(5) if twin else np.asarray(lens.distortion_opencv, float)


def twin_setup(args):
    """The twin's own calibration room: an empty table with the sheet on it, fresh for the sheet step."""
    TWIN_STATE.mkdir(parents=True, exist_ok=True)
    scene = TWIN_STATE / "sheet-on-table.json"
    scene.write_text(json.dumps(dict(note="The calibration sheet on an empty table, for ./so101 calibrate.",
                                     objects=[TWIN_SHEET])))
    args.scene, args.twin_state = str(scene), str(TWIN_STATE)
    args.fresh = args.step == "sheet"


# -- the sheet ----------------------------------------------------------------------------------------

def measure_sheet(station, args):
    if not args.square_mm:
        raise Refused("Give the sheet's square size: measure across five squares with a ruler and divide by "
                      "five (--square-mm 27.4). Nothing was measured.")
    from harness import real_bench as bench
    index = bench._device(args, "tower")
    if index is None or index < 0:
        raise Refused("The station has no overhead camera listed in station.toml.")
    cam = station._camera("tower", index)
    try:
        picture = cam.read()
    finally:
        cam.close()
    cv2.imwrite(str(measure_folder() / "sheet.jpg"), picture)
    K, D = _lens("tower", station.twin is not None)
    seen = sheet.find(picture, args.square_mm, K, D)
    if seen is None:
        raise Refused("The overhead camera doesn't see enough of the sheet. Lay it flat in front of the arms, "
                      "where both reach and nothing covers it, and try again. The picture is "
                      f"{measure_folder() / 'sheet.jpg'}.")
    verdict = sheet.lens_verdict(seen.rms_px)
    _save("sheet.json", dict(square_mm=args.square_mm, thickness_mm=args.thickness_mm, corners=seen.corners,
                             rms_px=seen.rms_px, lens=verdict, camera_from_sheet=seen.camera_from_sheet,
                             outline_mm=seen.outline_mm, stamp=time.strftime("%Y-%m-%d %H:%M")))
    cam_pos = -seen.camera_from_sheet[:, :3].T @ seen.camera_from_sheet[:, 3]
    print(f"Sheet: {seen.corners} corners seen; the overhead camera is {np.linalg.norm(cam_pos):.0f} mm from "
          f"the sheet's corner, {-cam_pos[2]:.0f} mm above the table.")
    print({"good": f"Lens: the lens model fits the sheet to {seen.rms_px:.2f} px. Good.",
           "usable": f"Lens: the lens model fits the sheet to {seen.rms_px:.2f} px: usable.",
           "measure": f"Lens: the lens model fits the sheet only to {seen.rms_px:.2f} px. This camera's lens "
                      "needs measuring; the guided lens step isn't written yet."}[verdict])
    print("Leave the sheet where it is for the arm steps: ./so101 calibrate arm --hand left, then --hand right.")
    return dict(ok=True, corners=seen.corners, rms_px=seen.rms_px, lens=verdict)


# -- an arm ---------------------------------------------------------------------------------------------

def spots():
    """The measuring spots in the arm's own frame: (tool point in mm, wrist roll in deg), in an order that keeps
    each move short."""
    out = []
    for i, forward in enumerate(SPOT_FORWARD_MM):
        pans = SPOT_PAN_DEG if i % 2 == 0 else SPOT_PAN_DEG[::-1]
        for pan in pans:
            for height, roll in SPOT_HEIGHT_ROLL:
                a = math.radians(pan)
                out.append((np.array([forward * math.cos(a), forward * math.sin(a), height]), roll))
    return out


def _consent(station, args, hand):
    if station.kind != "real" or args.yes:
        return
    message = (f"calibrate moves the {hand} arm: it switches on, rises, holds its hand over the sheet at about "
               f"{len(spots())} spots ({SPOT_FORWARD_MM[0]:.0f}-{SPOT_FORWARD_MM[-1]:.0f} mm in front of its base, "
               f"its hand {min(h for h, _ in SPOT_HEIGHT_ROLL):.0f} mm or more above the base), and folds. "
               "The other arm stays folded. Clear the table around the sheet, and keep the power switch within reach.")
    if not sys.stdin.isatty():
        raise Refused(message + " A person should start it in a terminal, or pass --yes once they have agreed. "
                      "Nothing moved.")
    print(message)
    input("Press Enter to start, or Ctrl-C to stop. ")


def measure_arm(station, args):
    hand = args.hand
    if hand is None:
        raise Refused("Name the arm: --hand left or --hand right.")
    if station.kind == "real" and not APPROVED_FOR_REAL_ARMS:
        raise Refused("The measuring moves wait for the kit owner's approval of their limits (SPOT_* in "
                      "harness/calibrate_station.py). Nothing moved.")
    measured_sheet = _load("sheet.json")
    if measured_sheet is None:
        raise Refused("Measure the sheet first: ./so101 calibrate sheet --square-mm ...")
    from harness import real_bench as bench
    name = f"{hand}_wrist"
    index = bench._device(args, name) if name in stations.current().cameras else None
    if index is None or index < 0:
        raise Refused(f"The {hand} arm has no wrist camera in station.toml. The arm step needs one: it looks at "
                      "the sheet from the hand.")
    if station.kind == "real":
        problems = stations.current().motor_problems()
        if problems:
            raise Refused(" ".join(problems) + " Nothing moved.")
        station.backend.motors_only = True       # the geometry is what this measures
    _consent(station, args, hand)
    for other in stations.current().hands:       # every arm folded before any moves
        with station.arm(other, SPEED_DEG_S) as each:
            if each.torque_on() and not each.is_folded():
                raise Refused(f"The {other} arm is up. Fold it first (./so101 fold). Nothing moved.")
    K, D = _lens(name, station.twin is not None)
    folder = measure_folder() / f"arm-{hand}"
    folder.mkdir(exist_ok=True)
    cam = station._camera(name, index)
    views, tried, square = [], 0, float(measured_sheet["square_mm"])
    try:
        arm = station.arm(hand, SPEED_DEG_S)
        with arm:
            arm.others = None
            arms = {hand: arm}
            arm.power_on(check=not args.no_check)
            hello._go(arms, {hand: dict(arm.wave.RAISED)}, SPEED_DEG_S)
            print(f"{hand} arm: switched on and raised; looking at the sheet from {len(spots())} spots.")
            for target, roll in spots():
                try:
                    q, _, _ = real_arm.solve_reach(target / 1000, np.array([0, 0, -1.0]), roll_deg=roll,
                                                   seed_deg=[arm.goal[j] for j in real_arm.ARM],
                                                   limits_deg=arm.limits(), max_tilt_deg=SPOT_TILT_DEG)
                except real_arm.Unreachable:
                    continue
                tried += 1
                hello._go(arms, {hand: dict(zip(real_arm.ARM, q))}, SPEED_DEG_S)
                real_arm.CLOCK.sleep(0.4)                       # let it stop shaking before the picture
                picture = cam.read()
                cv2.imwrite(str(folder / f"spot{tried:02d}.jpg"), picture)
                seen = sheet.find(picture, square, K, D)
                if seen is not None:
                    reading = arm.read()
                    views.append(hand_eye.View(hand_eye.hand_pose([reading[j] for j in real_arm.ARM]),
                                               seen.corner_px, seen.corner_mm, seen.camera_from_sheet))
            hello._fold_by_joints(arms, arm, SPEED_DEG_S)
        print(f"{hand} arm: folded, motors off. The wrist camera saw the sheet from {len(views)} of {tried} spots.")
    finally:
        cam.close()
    if len(views) < MIN_VIEWS:
        raise Refused(f"The wrist camera saw the sheet from only {len(views)} spots; {MIN_VIEWS} or more are "
                      f"needed. Move the sheet nearer the {hand} arm, within its reach, and run this again.")
    sheet_from_base, hand_from_camera, rms, spread_mm, spread_deg = hand_eye.solve(views, K, D)
    _save(f"arm-{hand}.json", dict(sheet_from_base=sheet_from_base, hand_from_camera=hand_from_camera, rms_px=rms,
                                   views=len(views), spread_mm=spread_mm, spread_deg=spread_deg,
                                   stamp=time.strftime("%Y-%m-%d %H:%M")))
    up = math.degrees(math.acos(np.clip(-sheet_from_base[2, 2], -1, 1)))
    truth = None
    if station.twin is not None:
        truth = _twin_truth(station, hand, measured_sheet["camera_from_sheet"], sheet_from_base)
        print(f"Twin check: the measured base is {truth[0]:.1f} mm and {truth[1]:.2f} degrees from the twin's own.")
    print(f"{hand} arm: its base is at {np.round(sheet_from_base[:3, 3]).astype(int).tolist()} mm on the sheet, "
          f"leaning {up:.1f} degrees from upright. The fit's corners land within {rms:.2f} px; leaving one spot out "
          f"moves the base at most {spread_mm:.1f} mm.")
    return dict(ok=True, views=len(views), rms_px=rms, spread_mm=spread_mm, twin_error=truth)


# -- save -----------------------------------------------------------------------------------------------

def new_calibration(old, measured_sheet, arms_measured, today):
    """The station's calibration.json contents with the measured geometry in the sheet's frame."""
    cal = json.loads(json.dumps(old))
    tower = cal["cameras"]["tower"]
    tower["camera_from_board_mm"] = np.asarray(measured_sheet["camera_from_sheet"]).tolist()
    tower["lens_quality"] = (f"not measured here: the copied lens model, checked against the flat sheet "
                             f"({measured_sheet['rms_px']:.2f} px, {measured_sheet['lens']})")
    outline = np.asarray(measured_sheet["outline_mm"], float)
    cal["table"] = dict(normal=[0.0, 0.0, 1.0], offset_mm=float(measured_sheet.get("thickness_mm") or 0.0),
                        hull_board_mm=outline.tolist())
    for hand, m in arms_measured.items():
        cal["arms"][hand]["board_from_base_mm"] = np.asarray(m["sheet_from_base"]).tolist()
        cal["arms"][hand]["source"] = (f"./so101 calibrate, {today}: the wrist camera saw the sheet from {m['views']} "
                                       f"spots ({m['rms_px']:.2f} px; leave-one-out {m['spread_mm']:.1f} mm)")
        wrist = cal["cameras"].get(f"{hand}_wrist")
        if wrist is not None:
            wrist["camera_from_flange_mm"] = np.linalg.inv(np.asarray(m["hand_from_camera"])).tolist()
            wrist["mount_quality"] = f"measured by ./so101 calibrate, {today}"
    notes = {k: v for k, v in cal.get("notes", {}).items() if k != "example"}
    notes["measured"] = (f"./so101 calibrate, {today}: one sheet ({measured_sheet['square_mm']} mm squares); "
                         "the board frame is the sheet's as it lay on the table")
    cal["notes"] = notes
    return cal


def save(station, args):
    here = stations.current()
    measured_sheet = _load("sheet.json")
    arms_measured = {hand: _load(f"arm-{hand}.json") for hand in here.hands}
    missing = (["the sheet (./so101 calibrate sheet)"] if measured_sheet is None else []) + \
              [f"the {hand} arm (./so101 calibrate arm --hand {hand})" for hand, m in arms_measured.items() if m is None]
    if missing:
        raise Refused("Still to measure: " + ", ".join(missing) + ". Nothing was written.")
    path = here.folder / "calibration.json"
    old = json.loads(path.read_text())
    cal = new_calibration(old, measured_sheet, arms_measured, time.strftime("%Y-%m-%d"))
    print("Measured:")
    print(f"  overhead camera: {measured_sheet['corners']} corners of the sheet, lens {measured_sheet['lens']} "
          f"({measured_sheet['rms_px']:.2f} px)")
    for hand, m in arms_measured.items():
        print(f"  {hand} arm: base at {np.round(np.asarray(m['sheet_from_base'])[:3, 3]).astype(int).tolist()} mm, "
              f"{m['views']} spots, {m['rms_px']:.2f} px, leave-one-out {m['spread_mm']:.1f} mm")
    if station.twin is not None:
        target = measure_folder() / "calibration-twin.json"
        target.write_text(json.dumps(cal, indent=1))
        print(f"Twin: written to {target}, not to calibration.json (the twin is built from calibration.json).")
        return dict(ok=True, written=str(target), calibration=cal)
    if not args.yes:
        if not sys.stdin.isatty():
            raise Refused("Saving replaces calibration.json: a person should agree in a terminal, or pass --yes "
                          "once they have. Nothing was written.")
        if input("Write these into calibration.json? The old one is kept as a backup. [y/N] ").strip().lower() != "y":
            raise Refused("Nothing was written.")
    backup = path.with_name(f"calibration.json.before-{time.strftime('%Y%m%d-%H%M%S')}")
    backup.write_text(path.read_text())
    path.write_text(json.dumps(cal, indent=1))
    print(f"Written: {path} (the old one is {backup.name}). Next: ./so101 doctor, then ./so101 hello: both arms "
          "dance and draw the heart. Watch both fingertips pass the same top and bottom points.")
    return dict(ok=True, written=str(path), backup=str(backup))


def status(station, args):
    here = stations.current()
    rows = [("sheet", _load("sheet.json"))] + [(f"{hand} arm", _load(f"arm-{hand}.json")) for hand in here.hands]
    for label, m in rows:
        print(f"  {'ok ' if m else '-- '}{label}" + (f"  ({m['stamp']})" if m else ""))
    print("  " + ("measured: calibration.json is this station's" if not here.problems(real=True) else
                  "calibration.json: " + " ".join(here.problems(real=True))))
    return dict(rows={label: bool(m) for label, m in rows})


def run(station, args):
    _TWIN["on"] = station.twin is not None
    try:
        return dict(sheet=measure_sheet, arm=measure_arm, save=save, status=status)[args.step](station, args)
    except Refused as error:
        print(f"calibrate: {error}")
        return dict(ok=False, reason=str(error))
