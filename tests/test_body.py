"""The arms' body model (motion/body.py): shapes that enclose the real parts, posed like the twin."""

import numpy as np
import pytest

from motion import body

mj = pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def twin():
    from sim_assets.twin import build_twin_model
    model, meta = build_twin_model([])
    board_from_world = np.linalg.inv(np.array(meta["world_from_board_m"]))
    return model, mj.MjData(model), board_from_world


def _pose(model, data, hand, q_deg, gripper):
    for j, v in zip(body.ARM, q_deg):
        data.qpos[model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"{hand}_{j}")]] = np.radians(v)
    data.qpos[model.jnt_qposadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, f"{hand}_gripper")]] = body.jaw_rad(gripper)
    mj.mj_kinematics(model, data)
    mj.mj_camlight(model, data)


def _mesh_points_board_mm(model, data, hand, board_from_world):
    out = []
    for g in range(model.ngeom):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if not name.startswith(hand + "_") or model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mesh]: model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        world = np.asarray(v, float) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        out.append(world)
    world = np.vstack(out)
    return (world @ board_from_world[:3, :3].T + board_from_world[:3, 3]) * 1000


def _outside_mm(points, b):
    """How far (mm) each point lies outside the union of the body's capsules (negative: inside)."""
    n = len(points)
    return np.min([body.segment_gaps(points, points, np.repeat(a[None], n, 0), np.repeat(e[None], n, 0)) - r
                   for a, e, r in zip(b.a, b.b, b.r)], axis=0)


@pytest.mark.parametrize("hand", ["left", "right"])
def test_the_shapes_enclose_every_part_of_the_arm_at_random_poses(twin, hand):
    model, data, board_from_world = twin
    rng = np.random.default_rng(3)
    for _ in range(6):
        q = rng.uniform(-80, 80, 5)
        grip = rng.uniform(0, 100)
        _pose(model, data, hand, q, grip)
        pts = _mesh_points_board_mm(model, data, hand, board_from_world)
        outside = _outside_mm(pts, body.arm_body(hand, q, grip))
        assert outside.max() < 1.0, (q, grip, outside.max())


@pytest.mark.parametrize("hand", ["left", "right"])
def test_the_wrist_camera_sits_inside_its_plate(twin, hand):
    model, data, board_from_world = twin
    q = [10, -20, 30, 40, 25]
    _pose(model, data, hand, q, 30)
    cam = data.cam_xpos[mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, f"{hand}_wrist")]
    cam_mm = (board_from_world[:3, :3] @ cam + board_from_world[:3, 3]) * 1000
    b = body.arm_body(hand, q, 30)
    plate = [i for i, p in enumerate(b.parts) if p == "camera"]
    inside = min(float(body.segment_gaps(cam_mm[None], cam_mm[None], b.a[[i]], b.b[[i]])[0] - b.r[i]) for i in plate)
    assert inside < -5, inside


def test_segment_gaps_matches_brute_force():
    rng = np.random.default_rng(0)
    a0, a1, b0, b1 = rng.normal(size=(4, 200, 3))
    a1[:10] = a0[:10]                                         # some segments are points
    t = np.linspace(0, 1, 201)
    brute = [np.min(np.linalg.norm((p + t[:, None] * (q - p))[:, None] - (r + t[:, None] * (s - r))[None], axis=2))
             for p, q, r, s in zip(a0, a1, b0, b1)]
    assert np.allclose(body.segment_gaps(a0, a1, b0, b1), brute, atol=2e-2)


def test_the_tower_stands_between_the_arms_from_the_table_to_its_camera():
    tower = body.tower_body()
    left, right = (body.arm_body(h, [0, 0, 0, 0, 0]) for h in ("left", "right"))
    foot, head = tower.a[0], tower.b[0]
    assert left.a[:, 0].mean() < foot[0] < right.a[:, 0].mean()
    assert abs(foot[2]) < 1 and head[2] < -250                 # board +Z is down: the head is high above the table
