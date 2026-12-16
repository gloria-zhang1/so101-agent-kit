"""The reach map: where each hand can put its gripper, and from which directions.

The first run builds the map (about 20 s per hand) and caches it under .cache/;
later runs load it.
"""

import json
import time

import mujoco as mj
import numpy as np
import pytest

from harness.contracts import HANDS, reason_code, to_mm, validate_skill_result
from sim_assets.live_sim import LiveSim
from sim_assets.objects import BoxSpec, RegionSpec, SceneSpec, resting_center
from world.reach_map import (DIRECTION_NAMES, DIRECTIONS, VOXEL_M, ReachMap, _Scratch, bare_station_model,
                             direction_bit, fingerprint)


pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.fixture(scope="module")
def model():
    return bare_station_model()


@pytest.fixture(scope="module")
def reach(model):
    return ReachMap.load_or_build(model)


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def mirrored_bits(mask):
    """Swap the +x and -x halves of every approach bit, for a map mirrored in x."""
    out = np.zeros_like(mask)
    for bit, name in enumerate(DIRECTION_NAMES):
        flipped = name.replace("+x", "#").replace("-x", "+x").replace("#", "-x")
        out |= ((mask >> np.uint32(bit)) & 1) << np.uint32(DIRECTION_NAMES.index(flipped))
    return out


def fk_points(model, hand, count, seed):
    """Site positions (mm) and tool-forward vectors of fresh collision-free configurations."""
    scratch = _Scratch(model, hand)
    arm, data = scratch.arm, scratch.data
    points, forward = [], []
    for q in np.random.default_rng(seed).uniform(arm.limits[:5, 0], arm.limits[:5, 1], (count, 5)):
        data.qpos[arm.qpos[:5]] = q
        mj.mj_kinematics(scratch.model, data)
        mj.mj_collision(scratch.model, data)
        if not data.ncon:
            points.append(to_mm(arm.site_xyz(data)))
            forward.append(arm.tool_forward(data))
    return points, forward


def test_direction_names_and_bits():
    assert len(DIRECTIONS) == 26 == len(set(DIRECTION_NAMES))
    np.testing.assert_allclose(np.linalg.norm(DIRECTIONS, axis=1), 1)
    assert DIRECTIONS[direction_bit("down")].tolist() == [0, 0, -1]
    assert direction_bit("-z") == direction_bit("down") == direction_bit([0.1, 0, -1])
    assert direction_bit("up") == direction_bit([0, 0, 5])
    assert direction_bit("+x-z") == direction_bit([1, 0, -1.1])
    for bad in ("sideways", [0, 0, 0], [1, 2]):
        with pytest.raises(ValueError):
            direction_bit(bad)


def test_maps_build_within_a_minute_per_hand(reach):
    for hand in HANDS:
        stats = reach.info["hands"][hand]
        assert stats["build_s"] < 60, stats
        assert stats["samples"] >= 300_000 and stats["voxels"] > 50_000


def test_left_and_right_maps_mirror_each_other(reach):
    grid = reach.grid
    # The grid is symmetric about x = 0, so reversing x mirrors it.
    assert grid.origin[0] == pytest.approx(-grid.shape[0]*grid.voxel/2)
    left, right = reach.masks[HANDS[0]][::-1], reach.masks[HANDS[1]]
    assert iou(left != 0, right != 0) >= .95
    down = np.uint32(direction_bit("down"))
    assert iou((left >> down & 1) == 1, (right >> down & 1) == 1) >= .85
    left = mirrored_bits(left)
    per_bit = [iou((left >> np.uint32(b) & 1) == 1, (right >> np.uint32(b) & 1) == 1)
               for b in range(len(DIRECTIONS)) if (right >> np.uint32(b) & 1).any()]
    assert np.mean(per_bit) >= .8


def test_sampled_configurations_fall_inside_the_map(model, reach):
    for hand in HANDS:
        points, forward = fk_points(model, hand, 3000, seed=12345)
        assert len(points) > 1500
        results = [reach.can_reach(hand, p) for p in points]
        inside = np.mean([r["ok"] for r in results])
        # Erosion trims a one-voxel shell, so points on the edge of reach fall just outside.
        misses = [r["measurements"]["distance_mm"] for r in results if not r["ok"]]
        assert inside >= .9, inside
        assert np.median(misses) <= 15
        with_approach = np.mean([reach.can_reach(hand, p, f)["ok"] for p, f in zip(points, forward)])
        assert with_approach >= .8, with_approach


def test_a_point_a_metre_away_is_unreachable(reach):
    far = [0., 1300., 100.]
    assert reach.reachable_by(far) == [] and reach.reachable_by(far, "down") == []
    for hand in HANDS:
        result = validate_skill_result(reach.can_reach(hand, far))
        assert reason_code(result) == "unreachable"
        measured = result["measurements"]
        assert measured["distance_mm"] > 500 and len(measured["nearest_mm"]) == 3
        assert reach.can_reach(hand, measured["nearest_mm"])["ok"]
        json.dumps(result)


def test_each_hand_reaches_its_own_side_and_both_reach_the_middle(reach):
    assert reach.reachable_by([-200., 250., 20.], "down") == ["left"]
    assert reach.reachable_by([200., 250., 20.], "down") == ["right"]
    assert reach.reachable_by([0., 250., 20.], "down") == ["left", "right"]
    ok = validate_skill_result(reach.can_reach("left", [-200., 250., 20.], "down"))
    assert ok["ok"] and ok["measurements"]["approach"] == "down"
    assert "down" in reach.approaches("left", [-200., 250., 20.])
    # Nothing below the table top.
    assert reach.reachable_by([-200., 250., -30.]) == []
    with pytest.raises(ValueError):
        reach.can_reach("both", [0, 250, 20])


def test_queries_take_under_a_millisecond(reach):
    rng = np.random.default_rng(5)
    points = rng.uniform([-600, -400, -20], [600, 700, 600], (2000, 3)).tolist()
    for hand in HANDS:
        reach.can_reach(hand, points[0])            # warm the nearest-point index
        reach.can_reach(hand, points[0], "down")
    started = time.perf_counter()
    for i, point in enumerate(points):
        reach.can_reach(HANDS[i % 2], point, None if i % 3 else "down")
    assert (time.perf_counter()-started)/len(points) < 1e-3


def test_cache_round_trip_and_location(reach, model, tmp_path):
    path = tmp_path / "reach.npz"
    reach.save(path)
    loaded = ReachMap.load(path)
    assert loaded.fingerprint == reach.fingerprint and loaded.info == reach.info
    for hand in HANDS:
        assert np.array_equal(loaded.masks[hand], reach.masks[hand])
    np.testing.assert_allclose(loaded.grid.origin, reach.grid.origin)
    cached = ReachMap.cache_path(model)
    assert cached.parent.name == ".cache" and cached.name == f"reach-{reach.fingerprint}.npz"
    assert cached.is_file()


def test_fingerprint_ignores_objects_but_not_build_settings(model):
    params = ReachMap.params()
    box = (.04, .04, .04)
    scene = SceneSpec("objects", objects=(BoxSpec("o1", "block", box, resting_center((.05, .25), box)),),
                      regions=(RegionSpec("r1", "zone", (0., .2), (.05, .04)),))
    assert fingerprint(scene.build()[0], params) == fingerprint(model, params)
    assert fingerprint(LiveSim().model, params) == fingerprint(model, params)
    assert fingerprint(model, ReachMap.params(seed=1)) != fingerprint(model, params)


def test_voxel_size_and_grid_floor(reach):
    assert reach.grid.voxel == VOXEL_M == .010
    assert reach.grid.origin[2] == pytest.approx(-.010)       # the table top


def test_summary_is_plain_json(reach):
    for hand, x in zip(HANDS, (-105., 105.)):
        summary = reach.summary(hand, pan_axis_mm=[x, 38.8, 72.4])
        json.dumps(summary)
        assert summary["volume_l"] > 50 and summary["max_height_mm"] > 300
        assert any(layer["ahead_y_mm"] for layer in summary["straight_down"])
        assert summary["sentence"].startswith(f"Pointing straight down, the {hand} hand")
