"""Measuring a station with one sheet: the sheet's pose, the wrist camera's hand-eye fit, the saved file, and
the whole measurement in the twin against the twin's own geometry."""
import json
import math
import types

import cv2
import numpy as np
import pytest

from harness import calibrate_station as cal
from perception import sheet
from world import hand_eye

K = np.array([[300.0, 0, 320], [0, 300.0, 240], [0, 0, 1]])


def _pose(rvec, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]
    T[:3, 3] = t
    return T


def _looking_down(centre_mm, height_mm, tilt):
    """camera_from_sheet for a camera height_mm above a sheet point, looking down at it, tilted a little."""
    sheet_from_camera = _pose(tilt, np.r_[centre_mm, -height_mm])
    return np.linalg.inv(sheet_from_camera)


def test_the_sheet_gives_the_cameras_pose_on_it():
    camera_from_sheet = _looking_down([110, 82], 420, [0.15, -0.1, 0.05])[:3]
    picture = np.full((480, 640, 3), 140, np.uint8)
    shot = sheet.place_on(picture, camera_from_sheet, 27.4, K)
    found = sheet.find(shot, 27.4, K, np.zeros(5))
    assert found is not None and found.corners >= 20 and found.rms_px < 0.6
    assert np.linalg.norm(found.camera_from_sheet[:, 3] - camera_from_sheet[:, 3]) < 2
    assert sheet.lens_verdict(0.4) == "good" and sheet.lens_verdict(1.5) == "usable" and sheet.lens_verdict(3) == "measure"
    assert sheet.find(picture, 27.4, K, np.zeros(5)) is None


def test_the_hand_eye_fit_recovers_the_base_and_the_camera_mount():
    """Made-up spots and a made-up arm: the fit finds where the base sits on the sheet and where the camera sits
    on the hand from the corners alone."""
    rng = np.random.default_rng(3)
    sheet_from_base = _pose([0.02, -0.03, 1.4], [140, 330, -5])
    hand_from_camera = _pose([0.1, -0.2, 0.05], [5, -40, 30])
    corners = np.c_[np.array([[x, y] for x in range(1, 8) for y in range(1, 6)], float) * 27.4, np.zeros(35)]
    views = []
    for _ in range(14):
        camera_from_sheet = _looking_down(rng.normal([110, 82], 25), rng.uniform(150, 230), rng.normal(0, 0.25, 3))
        base_from_hand = np.linalg.inv(sheet_from_base) @ np.linalg.inv(camera_from_sheet) @ np.linalg.inv(hand_from_camera)
        uv = cv2.projectPoints(corners, cv2.Rodrigues(camera_from_sheet[:3, :3])[0], camera_from_sheet[:3, 3], K, np.zeros(5))[0]
        px = uv.reshape(-1, 2) + rng.normal(0, 0.2, (35, 2))
        if not ((px > 0).all() and (px[:, 0] < 640).all() and (px[:, 1] < 480).all()):
            continue
        views.append(hand_eye.View(base_from_hand, px, corners, camera_from_sheet[:3]))
    found, mount, rms, spread_mm, _ = hand_eye.solve(views, K, np.zeros(5))
    assert np.linalg.norm(found[:3, 3] - sheet_from_base[:3, 3]) < 2 and hand_eye._angle(found, sheet_from_base) < 0.3
    assert np.linalg.norm(mount[:3, 3] - hand_from_camera[:3, 3]) < 2
    assert rms < 0.5 and spread_mm < 2


def test_the_saved_calibration_is_the_measured_one():
    old = {"format": "x", "cameras": {"tower": {"lens": {}, "camera_from_board_mm": [[0] * 4] * 3},
                                      "left_wrist": {"lens": {}, "camera_from_flange_mm": np.eye(4).tolist()}},
           "arms": {"left": {"board_from_base_mm": np.eye(4).tolist(), "joint_limits_deg": {"shoulder_pan": [-1, 1]}}},
           "table": {}, "notes": {"example": "measured on another station", "exported_from": "a rack"}}
    measured_sheet = dict(camera_from_sheet=np.eye(4)[:3].tolist(), rms_px=0.4, lens="good", square_mm=27.4,
                          thickness_mm=0.1, outline_mm=[[0, 0], [219, 0], [219, 164], [0, 164]])
    mount = _pose([0.1, 0.2, 0.3], [1, 2, 3])
    arm = dict(sheet_from_base=_pose([0, 0, 1], [100, 300, 0]).tolist(), hand_from_camera=mount.tolist(), views=20,
               rms_px=0.3, spread_mm=0.4)
    new = cal.new_calibration(old, measured_sheet, {"left": arm}, "2026-12-16")
    assert "example" not in new["notes"] and "measured" in new["notes"]
    assert new["arms"]["left"]["board_from_base_mm"] == arm["sheet_from_base"]
    assert new["arms"]["left"]["joint_limits_deg"] == {"shoulder_pan": [-1, 1]}
    assert np.allclose(new["cameras"]["left_wrist"]["camera_from_flange_mm"], np.linalg.inv(mount))
    assert new["table"]["normal"] == [0.0, 0.0, 1.0] and new["table"]["offset_mm"] == 0.1
    assert old["notes"]["example"]                      # the old contents are left as they were


def test_the_real_arms_wait_for_approval_and_a_person():
    station = types.SimpleNamespace(kind="real", twin=None)
    args = types.SimpleNamespace(hand="left", yes=False)
    if not cal.APPROVED_FOR_REAL_ARMS:
        with pytest.raises(cal.Refused, match="approval"):
            cal.measure_arm(station, args)
    with pytest.raises(cal.Refused, match="Nothing moved"):
        cal._consent(station, args, "left")              # pytest's stdin is not a terminal


@pytest.mark.mujoco
def test_the_whole_measurement_in_the_twin_finds_the_twins_own_station(tmp_path, monkeypatch, capsys):
    from harness import real_bench
    from world import station as stations
    monkeypatch.setattr(cal, "TWIN_STATE", tmp_path / "twin-calibrate")
    station_file = stations.current().folder / "calibration.json"
    before = station_file.read_bytes()
    assert real_bench.main(["calibrate", "sheet", "--twin", "--square-mm", str(cal.TWIN_SQUARE_MM)])["ok"]
    for hand in ("left", "right"):
        out = real_bench.main(["calibrate", "arm", "--twin", "--hand", hand])
        assert out["ok"] and out["views"] >= cal.MIN_VIEWS, capsys.readouterr().out
        mm, deg = out["twin_error"]
        assert mm < 8 and deg < 2
    saved = real_bench.main(["calibrate", "save", "--twin"])
    assert saved["ok"] and "calibration-twin" in saved["written"]
    assert "example" not in saved["calibration"]["notes"]
    assert station_file.read_bytes() == before             # the twin never writes the station's own file
