"""Sweep prediction and clearance for long hand moves.

Regression: in the first live Astra run (place_block, seed 0) the right hand's
joint-space swing toward the target pushed a neighbouring block for 3 s. Long
moves now predict the hand's sweep against perceived objects and detour or
refuse. Truth (simulator contacts) is read only here, to grade the skill.
"""

import math

import mujoco as mj
import numpy as np
import pytest

from eval.env import EvalEnv
from harness.sim_service import SkillStation
from motion.arm_index import ArmIndex
from motion.clearance import Obstacle, boxes_overlap, disallowed, obstacles_from_objects
from motion.ik import point_xyz, solve_from
from motion.servo import move_to, predict


def _rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def test_box_overlap_on_face_and_rotated_axes():
    eye, half = np.eye(3), np.ones(3)
    assert boxes_overlap(np.zeros(3), eye, half, np.zeros(3), eye, half)
    assert not boxes_overlap(np.zeros(3), eye, half, np.array([2.1, 0, 0]), eye, half)
    corner = 1 + math.sqrt(2)          # a cube turned 45 degrees pokes a corner this far out
    assert boxes_overlap(np.zeros(3), eye, half, np.array([corner - .1, 0, 0]), _rz(45), half)
    assert not boxes_overlap(np.zeros(3), eye, half, np.array([corner + .1, 0, 0]), _rz(45), half)


def test_obstacles_grow_by_margin_and_uncertainty_and_skip_excluded():
    objects = [dict(id="a", center_mm=[0, 200, 10], size_mm=[40, 20, 20], yaw_deg=30, tilt_deg=0, uncertainty_mm=3),
               dict(id="b", center_mm=[50, 200, 10], size_mm=[40, 40, 40], yaw_deg=0, tilt_deg=40, uncertainty_mm=3),
               dict(id="held", center_mm=[0, 0, 0], size_mm=[1, 1, 1], yaw_deg=0, tilt_deg=0, uncertainty_mm=0)]
    a, b = obstacles_from_objects(objects, margin_mm=12, exclude={"held"})
    assert a.id == "a" and np.allclose(a.half, [.035, .025, .025]) and a.yaw == pytest.approx(math.radians(30))
    c, s = math.cos(math.radians(40)), math.sin(math.radians(40))
    assert np.allclose(b.half, np.full(3, .02 * (c + s) + .015))      # tilted 40 degrees about an unknown axis
    assert a.margin == pytest.approx(.012) and np.allclose(a.tight().half, [.023, .013, .013])


def test_a_tilted_book_is_a_slanted_slab_not_a_ball():
    # Live run, unstack_book: a book tilted 26-32 degrees was modelled as the sphere around it
    # (about 90 mm in every direction) and refused 14 of Astra's moves, including pushing it.
    book = dict(id="book", center_mm=[0, 250, 30], size_mm=[150, 100, 20], yaw_deg=0, tilt_deg=30, uncertainty_mm=3)
    box, = obstacles_from_objects([book], margin_mm=0)
    sphere = math.sqrt(75 ** 2 + 50 ** 2 + 10 ** 2) / 1000
    assert box.half[2] < .05 < sphere and box.half[0] <= .079 and box.half[1] <= .059


def test_only_the_opening_and_closing_stretches_may_touch():
    sets = [{"a"}, {"a"}, set(), {"a"}, set(), {"a"}]
    assert disallowed(sets, "a") == [3]
    assert disallowed(sets, "a", allow_start=False) == [0, 1, 3]
    assert disallowed(sets, "a", allow_end=False) == [3, 5]
    assert disallowed([{"a"}] * 3, "a") == []
    # With fingertip travel, an end stretch is forgiven only for its first or last 40 mm.
    travel = [0., .015, .03, .05, .07, .085, .10]
    assert disallowed([{"a"}] * 7, "a", travel=travel) == [3]
    assert disallowed([{"a"}, {"a"}, set(), set(), set(), {"a"}, {"a"}], "a", travel=travel) == []


@pytest.mark.mujoco
def test_prediction_follows_the_real_move():
    env = EvalEnv("place_block", 0)
    station = SkillStation(env.station, env.perception)
    sim = station.context.sim
    arm = ArmIndex(sim.model, "right")
    goal = np.array([.15, .26, .08])
    down = np.array([0., 0., -1.])
    plan = solve_from(sim, "right", goal, approach=down, point="tips", tol_mm=3, tol_deg=5)
    samples, _ = predict(sim.model, sim.data.qpos.copy(), "right", goal, plan["q"], point="tips")
    scratch = mj.MjData(sim.model)
    predicted = []
    for q, _ in samples:
        scratch.qpos[:] = sim.data.qpos
        scratch.qpos[arm.qpos[:5]] = q
        mj.mj_kinematics(sim.model, scratch)
        predicted.append(point_xyz(scratch, arm, "tips"))
    before = len(env.station.trace)
    moved = move_to(sim, "right", goal, approach=down, point="tips", ik=plan, mux=station.context.mux)
    assert moved["ok"], moved["reason"]
    actual = np.array([s["tips"]["right"] for s in env.station.trace[before:]])
    predicted = np.array(predicted)
    # The predicted low point and path stay within 10 mm of what the hand really did.
    assert abs(actual[:, 2].min() - predicted[:, 2].min()) < .010
    nearest = np.min(np.linalg.norm(actual[:, None, :] - predicted[None, :, :], axis=2), axis=1)
    assert nearest.max() < .012


@pytest.mark.mujoco
def test_grasp_and_place_no_longer_push_the_neighbour():
    env = EvalEnv("place_block", 0)
    station = SkillStation(env.station, env.perception)
    grasped = station.registry.run(station.context, "grasp", {"hand": "right", "object_id": "o7"})
    placed = station.registry.run(station.context, "place", {"hand": "right", "region_id": "z7"})
    assert grasped["ok"] and placed["ok"], (grasped["reason"], placed["reason"])
    pushed = max(s["objects"]["o6"]["force"]["right"] for s in env.station.trace)
    assert pushed == 0.
    result = env.finish()
    assert result["score"] == 7 and result["details"]["final"]["others_moved_mm"]["o6"] < .5


@pytest.mark.mujoco
def test_an_unavoidable_obstacle_is_refused_without_moving():
    env = EvalEnv("place_block", 0)
    station = SkillStation(env.station, env.perception)
    sim = station.context.sim
    arm = ArmIndex(sim.model, "right")
    start = point_xyz(sim.data, arm, "tips").copy()
    # A tall wall standing between the hand (x = 106 mm) and a goal nearer the middle of the table.
    wall = Obstacle("wall", (.06, .25, .30), (.01, .15, .40))
    goal = np.array([.02, .22, .06])
    moved = move_to(sim, "right", goal, approach=np.array([0., 0., -1.]), point="tips", obstacles=[wall],
                    mux=station.context.mux)
    assert not moved["ok"] and moved["reason"].startswith("blocked") and "wall" in moved["reason"]
    assert moved["measurements"]["hand_moved"] is False
    assert np.linalg.norm(point_xyz(sim.data, arm, "tips") - start) < .001


def test_the_crossing_floor_counts_only_what_the_hand_passes_over():
    from motion.servo import _passes_over
    beside = Obstacle("beside", (.0, .10, .05), (.02, .02, .05))
    under = Obstacle("under", (.0, .0, .05), (.02, .02, .05))
    start, end = np.array([-.10, 0., .1]), np.array([.10, 0., .1])
    assert _passes_over(under, start, end) and not _passes_over(beside, start, end)


@pytest.mark.mujoco
def test_a_detour_result_is_json_safe():
    # Live run, slide_book seed 0: a detour's lifted flag was a numpy bool and crashed the episode log.
    import json
    from skills.manipulation import surroundings
    env = EvalEnv("place_block", 0)
    station = SkillStation(env.station, env.perception)
    ctx = station.context
    goal = np.array([.152, .300, .064])
    moved = move_to(ctx.sim, "right", goal, approach=np.array([0., 0., -1.]), point="tips", mux=ctx.mux,
                    **surroundings(ctx, "right"))
    assert moved["measurements"].get("route") == "detour"
    json.dumps(moved)
