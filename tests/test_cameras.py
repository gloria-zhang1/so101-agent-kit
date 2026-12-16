"""Camera geometry read from the station file: tower rays, table points and projection agree."""
import shutil

import numpy as np
import pytest

from perception import cameras
from world import station

EXAMPLE = station.EXAMPLE


@pytest.fixture
def example():
    yield station.use(EXAMPLE)
    station.use(None)


def test_table_points_round_trip_through_the_tower(example):
    rays = cameras.StationRays()
    checked = 0
    for x in range(-150, 301, 50):
        for y in range(-100, 201, 50):
            z = (rays.table_offset - rays.table_normal[0] * x - rays.table_normal[1] * y) / rays.table_normal[2]
            uv = rays.project("tower", [[x, y, z]])[0]
            if uv is None:            # outside the tower's calibrated picture
                continue
            try:
                back = rays.table_point("tower", uv)
            except ValueError:        # outside the measured part of the table
                continue
            assert np.allclose(back, [x, y, z], atol=1e-3)
            checked += 1
    assert checked >= 5


def test_wrist_rays_need_a_measured_pose(example):
    with pytest.raises(ValueError, match="observed metric camera pose"):
        cameras.StationRays().ray("left_wrist", [320, 240])


def test_unknown_camera_is_refused(example):
    with pytest.raises(ValueError, match="no camera called"):
        cameras.lens_profile("ceiling")


def test_uncalibrated_station_has_no_rays(tmp_path):
    folder = tmp_path / "station"
    shutil.copytree(EXAMPLE, folder)
    (folder / "calibration.json").unlink()
    try:
        station.use(folder)
        with pytest.raises(ValueError, match="table plane is not measured"):
            cameras.StationRays()
    finally:
        station.use(None)
