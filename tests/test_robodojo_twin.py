"""RoboDojo-RC Tier 1 on the twin (eval/robodojo_twin.py): the six tables start settled, nothing done scores 0,
finished states score 1 by the rubric, and the milestones in between score as the rubric says."""

import json

import mujoco as mj
import numpy as np
import pytest

from eval import robodojo_twin as rc
from harness import real_twin


def _twin(tmp_path, name, seed=0):
    scene, task = rc.scene(name, seed)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(scene))
    return real_twin.Twin(path, state_dir=tmp_path / f"{name}-twin", fresh=True), scene, task


def _grade(twin, task, tmp_path):
    twin.save()
    return rc.grade(task, tmp_path / f"{task['rc_task']}-twin" / real_twin.TRACK_FILE)


def _put(twin, oid, board_xy, height_mm, z_axis=(0, 0, 1.0), x_axis=None):
    """Teleport a free object: its centre over board_xy at height_mm, its own z axis along z_axis (world)."""
    w = twin.world_from_board
    pos = w[:3, :3] @ (np.r_[board_xy, 0.0] / 1000) + w[:3, 3]
    pos[2] = height_mm / 1000
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    x = np.asarray(x_axis if x_axis is not None else ([1.0, 0, 0] if abs(z[0]) < .9 else [0, 1.0, 0]), float)
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    quat = np.zeros(4)
    mj.mju_mat2Quat(quat, R.flatten())
    joint = twin.data.joint(oid)
    joint.qpos[:3], joint.qpos[3:7], joint.qvel[:] = pos, quat, 0
    mj.mj_forward(twin.model, twin.data)


def _where(scene, oid):
    return next(o["board_mm"] for o in scene["objects"] if o["id"] == oid)


@pytest.mark.parametrize("name", list(rc.TASKS))
def test_each_table_starts_settled_and_nothing_done_scores_zero(tmp_path, name):
    twin, scene, task = _twin(tmp_path, name)
    start = twin.truth()
    for o in scene["objects"]:
        assert np.linalg.norm(np.subtract(start[o["id"]]["board_mm"][:2], o["board_mm"])) < 8, o["id"]
    twin.step(1.0)
    grade = _grade(twin, task, tmp_path)
    assert grade["score"] == 0 and not grade["success"], grade
    twin.close()


def test_stacked_bowls_score_one_and_two_score_half(tmp_path):
    twin, scene, task = _twin(tmp_path, "stack_bowls")
    base = _where(scene, "blue_bowl")
    _put(twin, "pink_bowl", base, 20)
    twin.step(1.5)
    assert _grade(twin, task, tmp_path)["score"] == 0.5
    _put(twin, "green_bowl", base, 40)
    twin.step(1.5)
    grade = _grade(twin, task, tmp_path)
    assert grade["score"] == 1.0 and grade["success"], grade
    twin.close()


def test_the_safe_scores_three_inside_and_one_with_the_lid_down(tmp_path):
    twin, scene, task = _twin(tmp_path, "store_in_safe")
    centre = np.array(_where(scene, "safe"))
    for k, oid in enumerate(("small_plush", "keychain", "lemon")):
        _put(twin, oid, centre + [(k - 1) * 55, 0], 35 + 10 * k)
    twin.step(1.5)
    assert _grade(twin, task, tmp_path)["score"] == 0.75
    twin.data.joint("safe_lid").qpos[0] = np.radians(125)      # past its balance point (about 110 deg): it falls shut
    mj.mj_forward(twin.model, twin.data)
    twin.step(2.0)
    grade = _grade(twin, task, tmp_path)
    assert grade["closed"] and grade["score"] == 1.0, grade
    twin.close()


def test_the_cap_on_the_pen_scores_one_and_stays_on(tmp_path):
    twin, scene, task = _twin(tmp_path, "cap_pen")
    pen = twin.data.body("pen")
    axis = pen.xmat.reshape(3, 3)[:, 2].copy()
    tip = twin.board_mm(pen.xpos + axis * (0.0725 - 0.020 + 0.025))[:2]    # cap centre: 20 mm over the pen's end
    flat = np.r_[axis[:2], 0.0]
    _put(twin, "pen", twin.board_mm(pen.xpos)[:2], 6, z_axis=flat)
    _put(twin, "cap", tip, 6, z_axis=flat)
    twin.step(1.5)
    grade = _grade(twin, task, tmp_path)
    assert grade["cap_on_at_end"] and grade["score"] == 1.0, grade
    twin.close()


def test_three_standing_bottles_score_one(tmp_path):
    twin, scene, task = _twin(tmp_path, "stand_up_bottles")
    for oid in ("bottle_1", "bottle_2", "bottle_3"):
        _put(twin, oid, _where(scene, oid), 106)                   # 210 mm bottles stand on their base
    twin.step(1.5)
    grade = _grade(twin, task, tmp_path)
    assert grade["score"] == 1.0 and len(grade["standing_at_end"]) == 3, grade
    twin.close()


def test_sorting_scores_by_kind_and_a_mixed_basket_scores_nothing(tmp_path):
    twin, scene, task = _twin(tmp_path, "sort_objects")
    plush_at, marker_at = np.array(_where(scene, "basket_1")), np.array(_where(scene, "basket_2"))
    for k, oid in enumerate(("dog_plush", "otter_plush", "teddy_plush")):
        _put(twin, oid, plush_at + [0, (k - 1) * 30], 40 + 30 * k)
    for k, oid in enumerate(("highlighter", "paint_marker", "dryerase_marker")):
        _put(twin, oid, marker_at + [(k - 1) * 40, 0], 20, z_axis=(0, 1.0, 0))
    twin.step(1.5)
    grade = _grade(twin, task, tmp_path)
    assert grade["score"] == 1.0, grade
    _put(twin, "highlighter", plush_at + [60, 30], 90, z_axis=(0, 1.0, 0))   # a marker in with the plush
    twin.step(1.5)
    grade = _grade(twin, task, tmp_path)
    assert grade["score"] == pytest.approx(0.33), grade                     # the plush basket 0, the markers 0.33
    twin.close()


# -- milestones, from hand-made trial records ------------------------------------------------------------

def _row(t, objects, contacts=None):
    """objects: {id: (x, y, height, z axis (world))}."""
    return dict(t=t, o={k: [x, y, h, *z, 1.0, 0.0, 0.0] for k, (x, y, h, z) in objects.items()},
                c={k: sorted(v) for k, v in (contacts or {}).items()})


def _graded(task, rows, tmp_path):
    path = tmp_path / "track.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rc.grade(task, path)


UP = (0, 0, 1.0)


def test_pack_and_pour_counts_packing_lifting_and_only_poured_fruit(tmp_path):
    _, task = rc.scene("pack_and_pour_fruit")
    small, big = (140, -40), (-110, -120)
    fruits = ("lemon", "pear", "plum")
    on_table = {f: (0 + 60 * k, 60, 22, UP) for k, f in enumerate(fruits)}
    bowls = {"blue_bowl": (*small, 0, UP), "white_bowl": (*big, 0, UP)}
    table = {b: {"table"} for b in bowls}
    start = _row(0, {**on_table, **bowls}, table)
    packed = _row(1, {**{f: (*small, 20, UP) for f in fruits}, **bowls}, table)
    lifted = _row(2, {**{f: (*small, 120, UP) for f in fruits}, "blue_bowl": (*small, 100, UP),
                      "white_bowl": bowls["white_bowl"]}, {"blue_bowl": {"left"}, "white_bowl": {"table"}})
    poured = _row(3, {**{f: (*big, 30, UP) for f in fruits}, **bowls}, table)
    assert _graded(task, [start, packed], tmp_path)["score"] == 0.5
    assert _graded(task, [start, packed, lifted], tmp_path)["score"] == 0.7
    assert _graded(task, [start, packed, lifted, poured], tmp_path)["score"] == 1.0
    placed = _row(2.5, {**{f: (*small, 120, UP) for f in fruits[:2]}, "plum": (*big, 60, UP),
                        "blue_bowl": (*small, 100, UP), "white_bowl": bowls["white_bowl"]},
                  {"plum": {"right"}, "blue_bowl": {"left"}})
    assert _graded(task, [start, packed, lifted, placed, poured], tmp_path)["score"] == 0.9   # the plum was carried


def test_cap_pen_milestones_need_both_parts_in_the_air(tmp_path):
    _, task = rc.scene("cap_pen")
    flat = (1.0, 0, 0)
    start = _row(0, {"pen": (100, -40, 4, flat), "cap": (-50, -40, 6, flat)}, {"pen": {"table"}, "cap": {"table"}})
    pen_up = _row(1, {"pen": (100, -40, 60, flat), "cap": (-50, -40, 6, flat)}, {"pen": {"right"}, "cap": {"table"}})
    both = _row(2, {"pen": (100, -40, 60, flat), "cap": (-50, -40, 60, flat)}, {"pen": {"right"}, "cap": {"left"}})
    meet = _row(3, {"pen": (20, -40, 60, flat), "cap": (110, -40, 60, flat)},
                {"pen": {"right", "cap"}, "cap": {"left", "pen"}})
    assert _graded(task, [start, pen_up], tmp_path)["score"] == 0.2
    assert _graded(task, [start, pen_up, both], tmp_path)["score"] == 0.5
    assert _graded(task, [start, pen_up, both, meet], tmp_path)["score"] == 0.75


def test_bottle_milestones_keep_their_credit(tmp_path):
    _, task = rc.scene("stand_up_bottles")
    lying = (1.0, 0, 0)
    tilted = (np.cos(np.radians(60)), 0, np.sin(np.radians(60)))
    ids = ("bottle_1", "bottle_2", "bottle_3")
    table = {b: {"table"} for b in ids}
    start = _row(0, {b: (60 * k, -40, 27, lying) for k, b in enumerate(ids)}, table)
    two_up = _row(1, {"bottle_1": (0, -40, 80, UP), "bottle_2": (60, -40, 80, UP), "bottle_3": (120, -40, 60, tilted)},
                  table)
    knocked = _row(2, {b: (60 * k, -40, 27, lying) for k, b in enumerate(ids)}, table)
    assert _graded(task, [start, two_up, knocked], tmp_path)["score"] == 0.85
