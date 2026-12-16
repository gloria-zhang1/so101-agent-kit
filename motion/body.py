"""The arms' own shape, for keeping them clear of each other and of the tower.

Each arm is the SO-101's real parts: the base, the servos and printed links, the hand, both jaws, and the
wrist camera on its plate. The camera sits about 70 mm out on the back of the hand and turns with wrist
roll, so it is what most often comes close to the other arm or the tower (the owner, 2026-12-14: the jaws
themselves may touch tip to tip). The tower is a pole standing between the arms, with its camera on top.

Two layers, so a check is both exact and fast:
- capsules (a segment and a radius) that enclose each part: a quick lower bound on any gap;
- points spread over the parts' surfaces (about 2.5 mm apart): the gap itself, measured only where the
  capsules say two parts may be close.

- Link capsules and surface points come from the SO-101 model's part meshes (make_shapes(), saved in
  body_shapes.json and body_points.npz); the tests check that every mesh vertex lies inside the capsules.
- The camera comes from each arm's hand-eye calibration (where the camera sits on the hand); the plate's
  size is an estimate from the station photos (a square plate about 44 mm across).
- The tower comes from the tower camera's calibration; its pole and head sizes are estimates.

Everything here is numpy: the real arms' Python has no MuJoCo. Gaps are surface to surface, in mm.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from motion import kinematics as kin
from world.station import board_from_base as _station_board_from_base, wrist_mount
from perception.cameras import StationRays

SHAPES = Path(__file__).with_name("body_shapes.json")
POINTS = Path(__file__).with_name("body_points.npz")
LINKS = ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper")   # the bodies the five arm joints turn
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# The moving jaw's angle for a gripper reading (0-100), as in the twin (harness/real_twin.jaw_rad).
JAW_DEG_AT_ZERO = -10.0
JAW_DEG_PER_UNIT = 1.1
OPEN_READING = 100.0          # a jaw whose reading is unknown counts as wide open

# Wrist camera plate, in the camera's own frame (x right, y down, z along the view), mm. Estimates from the
# station photos: a square board on a printed plate, the lens in front, wires behind.
PLATE_HALF_MM = 22.0
PLATE_BACK_MM = 12.0          # behind the lens centre
PLATE_FRONT_MM = 8.0          # in front of it
BRACKET_RADIUS_MM = 10.0      # the arm that holds the plate out from the hand
HAND_EDGE_MM = 25.0           # where the bracket leaves the hand, along the hand's +y (toward the camera)

# Tower: a pole from the table up to the tower camera, and the camera's head. Estimates until measured.
TOWER_POLE_RADIUS_MM = 25.0
TOWER_HEAD_RADIUS_MM = 35.0

PITCH_MM = 2.5                # spacing of the surface points
DEEP_MM = 30.0                # a point this far inside another part's capsule is inside the part itself
REFINE_MM = 30.0              # pairs with more spare room than this by their capsules are not measured point by point

PART_NAMES = {"base": "base", "shoulder": "shoulder", "upper_arm": "upper arm", "lower_arm": "forearm",
              "wrist": "wrist", "hand": "hand", "fixed_jaw": "fixed jaw", "moving_jaw": "moving jaw",
              "camera": "wrist camera", "pole": "tower", "head": "tower camera"}
JAWS = ("fixed_jaw", "moving_jaw")


@dataclass
class Body:
    """Parts in the board frame (mm): capsules (part names, segment ends a and b, radii r) and, for each
    capsule, the surface points it encloses (pts, with pid the capsule index; pad: how far the part's
    surface can lie from its nearest point)."""
    owner: str
    parts: list
    a: np.ndarray
    b: np.ndarray
    r: np.ndarray
    pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pid: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    pad: float = 0.0

    def __len__(self):
        return len(self.parts)

    def label(self, i):
        part = PART_NAMES.get(self.parts[i], self.parts[i])
        return part if self.owner == "tower" else f"{self.owner} {part}"

    def points(self, i):
        if not hasattr(self, "_split"):
            order = np.argsort(self.pid, kind="stable")
            edges = np.searchsorted(self.pid[order], np.arange(len(self) + 1))
            self._split = [self.pts[order[edges[k]:edges[k + 1]]] for k in range(len(self))]
        return self._split[i]


# -- geometry ------------------------------------------------------------------------------------------

def segment_gaps(a0, a1, b0, b1):
    """Shortest distance between segments a0-a1 and b0-b1, row by row (arrays of shape (n, 3))."""
    a0, a1, b0, b1 = (np.asarray(v, float) for v in (a0, a1, b0, b1))
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    eps = 1e-12
    safe_a, safe_e = np.where(a > eps, a, 1.0), np.where(e > eps, e, 1.0)
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0, 1), 0.0)
    t = (b * s + f) / safe_e
    s = np.where(t < 0, np.clip(-c / safe_a, 0, 1), np.where(t > 1, np.clip((b - c) / safe_a, 0, 1), s))
    t = np.clip(t, 0, 1)
    # Degenerate segments (points).
    point_a, point_e = a <= eps, e <= eps
    s = np.where(point_a, 0.0, np.where(point_e, np.clip(-c / safe_a, 0, 1), s))
    t = np.where(point_e, 0.0, np.where(point_a, np.clip(f / safe_e, 0, 1), t))
    return np.linalg.norm((a0 + d1 * s[:, None]) - (b0 + d2 * t[:, None]), axis=1)


def point_segment_gaps(points, a, b):
    """Distance from each point to the segment a-b."""
    n = len(points)
    return segment_gaps(points, points, np.repeat(np.asarray(a, float)[None], n, 0),
                        np.repeat(np.asarray(b, float)[None], n, 0))


def gaps(A: Body, B: Body):
    """Capsule gap (mm) between every capsule of A and every capsule of B: shape (len(A), len(B)).
    A lower bound on the parts' real gap."""
    i, j = np.meshgrid(np.arange(len(A)), np.arange(len(B)), indexing="ij")
    i, j = i.ravel(), j.ravel()
    d = segment_gaps(A.a[i], A.b[i], B.a[j], B.b[j]) - A.r[i] - B.r[j]
    return d.reshape(len(A), len(B))


def _nearest(P, Q, chunk=512):
    best = np.inf
    for k in range(0, len(P), chunk):
        d = np.einsum("ijk,ijk->ij", P[k:k + chunk, None] - Q[None], P[k:k + chunk, None] - Q[None])
        best = min(best, float(d.min()))
    return float(np.sqrt(best))


def fine_gap(A: Body, i, B: Body, j):
    """The real gap (mm) between part i of A and part j of B, from their surface points. Negative: they
    overlap (a point lies deep inside the other's capsule)."""
    P, Q = A.points(i), B.points(j)
    if len(P) and len(Q):
        gap = _nearest(P, Q) - A.pad - B.pad
        depth = max(float(np.max(B.r[j] - point_segment_gaps(P, B.a[j], B.b[j]))),
                    float(np.max(A.r[i] - point_segment_gaps(Q, A.a[i], A.b[i]))))
        return -depth if depth > DEEP_MM else gap
    if len(P):
        return float(np.min(point_segment_gaps(P, B.a[j], B.b[j]))) - B.r[j] - A.pad
    if len(Q):
        return float(np.min(point_segment_gaps(Q, A.a[i], A.b[i]))) - A.r[i] - B.pad
    return float(gaps(Body("", [None], A.a[[i]], A.b[[i]], A.r[[i]]), Body("", [None], B.a[[j]], B.b[[j]], B.r[[j]]))[0, 0])


def closest(A: Body, B: Body, allowed=None):
    """The pair of parts with the least spare room against its allowed gap.

    allowed(part_a, part_b) -> mm the pair must keep (None: every pair 0, so the smallest gap wins).
    Returns dict(gap_mm, need_mm, a, b), or None for an empty body. Only pairs whose capsules come within
    REFINE_MM of their allowed gap are measured point by point; farther ones report the capsule gap, a lower
    bound."""
    if not len(A) or not len(B):
        return None
    g = gaps(A, B)
    need = np.zeros_like(g) if allowed is None else \
        np.array([[allowed(pa, pb) for pb in B.parts] for pa in A.parts], float)
    spare = g - need
    slack = A.pad + B.pad + 1.0          # points may sit this far outside their capsule bound
    best = None
    for flat in np.argsort(spare, axis=None):
        i, j = divmod(int(flat), len(B))
        if best is not None and spare[i, j] - slack >= best[0]:
            break
        gap = g[i, j] if spare[i, j] - slack >= REFINE_MM else fine_gap(A, i, B, j)
        if best is None or gap - need[i, j] < best[0]:
            best = (gap - need[i, j], i, j, gap)
    _, i, j, gap = best
    return dict(gap_mm=round(gap, 1), need_mm=None if allowed is None else float(need[i, j]),
                a=A.label(i), b=B.label(j))


# -- the arm -------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def shapes():
    """Link capsules and surface points (metres, each in its link's frame) and the moving jaw's mounting."""
    data = json.loads(SHAPES.read_text())
    caps = {link: [(c["part"], np.array(c["a"]), np.array(c["b"]), float(c["r"])) for c in items]
            for link, items in data["capsules"].items()}
    with np.load(POINTS) as z:
        points = {link: (z[f"{link}_pts"].astype(float), z[f"{link}_cap"].astype(int)) for link in caps}
    jaw = data["moving_jaw_frame"]
    return caps, points, np.array(jaw["pos"]), np.array(jaw["rot"]), float(data["pad_mm"])


def jaw_rad(reading):
    return np.radians(JAW_DEG_AT_ZERO + JAW_DEG_PER_UNIT * float(reading))


def link_frames(q_deg, gripper=None):
    """Each link's frame (position m, rotation) in the arm's base frame, for five joint angles (deg).
    The chain is the same one the arm's kinematics and the twin use (station_kinematics._ORIGINS)."""
    q = np.radians(np.asarray(q_deg, float)[:5])
    pos, rot = np.zeros(3), np.eye(3)
    frames = {"base": (pos, rot)}
    for link, angle, (xyz, rotation) in zip(LINKS, q, kin._ORIGINS, strict=True):
        pos = pos + rot @ xyz
        rot = rot @ rotation @ kin._rz(angle)
        frames[link] = (pos, rot)
    _, _, jaw_pos, jaw_rot, _ = shapes()
    gpos, grot = frames["gripper"]
    frames["moving_jaw"] = (gpos + grot @ jaw_pos,
                            grot @ jaw_rot @ kin._rz(jaw_rad(OPEN_READING if gripper is None else gripper)))
    return frames


def _grid(lo, hi, pitch):
    n = max(2, int(np.ceil((hi - lo) / pitch)) + 1)
    return np.linspace(lo, hi, n)


@lru_cache(maxsize=4)
def camera_shape(hand):
    """The wrist camera and its bracket in the hand's (gripper link's) frame, metres: capsules, and surface
    points with the capsule each belongs to. None of each when the hand has no wrist camera."""
    mount = wrist_mount(hand)
    if mount is None:
        return (), np.zeros((0, 3)), np.zeros(0, int)
    hand_from_cam = np.linalg.inv(np.asarray(mount, float))     # mm
    R, t = hand_from_cam[:3, :3], hand_from_cam[:3, 3]
    z0, z1 = -PLATE_BACK_MM, PLATE_FRONT_MM
    mid_z, half_y = (z0 + z1) / 2, PLATE_HALF_MM / 2
    radius = float(np.hypot(half_y, (z1 - z0) / 2))
    caps = []
    for y in (-half_y, half_y):                       # two capsules along the plate's x cover the square
        caps.append(("camera", t + R @ np.array([-PLATE_HALF_MM, y, mid_z]),
                     t + R @ np.array([PLATE_HALF_MM, y, mid_z]), radius))
    root = np.array([t[0], min(HAND_EDGE_MM, t[1]), t[2]])
    caps.append(("camera", root, t.copy(), BRACKET_RADIUS_MM))
    # The plate's surface (a box), in the camera frame, then the bracket's (a cylinder).
    xs, zs = _grid(-PLATE_HALF_MM, PLATE_HALF_MM, PITCH_MM), _grid(z0, z1, PITCH_MM)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    faces = [np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)] for z in (z0, z1)]
    for s in (-PLATE_HALF_MM, PLATE_HALF_MM):
        U, Z = np.meshgrid(xs, zs, indexing="ij")
        faces += [np.c_[np.full(U.size, s), U.ravel(), Z.ravel()], np.c_[U.ravel(), np.full(U.size, s), Z.ravel()]]
    with _quiet_matmul():
        plate = _finite(np.vstack(faces) @ R.T + t)
        pid = np.where(_finite((plate - t) @ R[:, 1]) < 0, 0, 1)
    axis = t - root
    length = float(np.linalg.norm(axis))
    u = axis / max(length, 1e-9)
    v = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < .9 else np.cross(u, [0, 1.0, 0])
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    ang = np.linspace(0, 2 * np.pi, int(2 * np.pi * BRACKET_RADIUS_MM / PITCH_MM), endpoint=False)
    s = _grid(0, length, PITCH_MM)
    S, A = np.meshgrid(s, ang, indexing="ij")
    bracket = root + S.ravel()[:, None] * u + BRACKET_RADIUS_MM * (np.cos(A).ravel()[:, None] * v + np.sin(A).ravel()[:, None] * w)
    caps_m = tuple((part, a / 1000, b / 1000, r / 1000) for part, a, b, r in caps)
    pts = np.vstack([plate, bracket]) / 1000
    ids = np.concatenate([pid, np.full(len(bracket), 2)])
    return caps_m, pts, ids


def _quiet_matmul():
    """NumPy 2 on macOS (Apple's Accelerate) warns "divide by zero / overflow / invalid value in matmul" on
    some array shapes when nothing is wrong: the products are finite and match a BLAS-free einsum to 1e-13.
    The warnings flooded every bench run, so they are silenced here and each product is checked instead."""
    return np.errstate(divide="ignore", over="ignore", invalid="ignore")


def _finite(values):
    if not np.isfinite(values).all():
        raise FloatingPointError("the body model produced a non-finite point; this is a bug, not a pose problem")
    return values


@lru_cache(maxsize=4)
def _board_from_base(hand):
    return _station_board_from_base(hand)


def arm_body(hand, q_deg, gripper=None):
    """One arm's parts in the board frame (mm), at five joint angles (deg) and a gripper reading."""
    caps, points, _, _, pad = shapes()
    frames = link_frames(q_deg, gripper)
    T = _board_from_base(hand)
    parts, a, b, r, pts, pid = [], [], [], [], [], []

    def add(frame, items, cloud):
        pos, rot = frame
        M, o = T[:3, :3] @ rot * 1000, T[:3, :3] @ pos * 1000 + T[:3, 3]
        first = len(parts)
        for part, pa, pb, radius in items:
            parts.append(part)
            a.append(M @ pa + o)
            b.append(M @ pb + o)
            r.append(radius * 1000)
        if cloud is not None and len(cloud[0]):
            with _quiet_matmul():
                pts.append(_finite(cloud[0] @ M.T + o))
            pid.append(cloud[1] + first)

    for link in ("base",) + LINKS + ("moving_jaw",):
        add(frames[link], caps.get(link, ()), points.get(link))
    cam_caps, cam_pts, cam_ids = camera_shape(hand)
    add(frames["gripper"], cam_caps, (cam_pts, cam_ids))
    return Body(hand, parts, np.array(a), np.array(b), np.array(r), np.vstack(pts), np.concatenate(pid), pad)


TOWER_POLE_BELOW_CAMERA_MM = 60.0   # the twin's pole stops this far below the camera
TOWER_POLE_BEHIND_MM = 30.0         # a stand's pole stands behind its camera (away from where it looks)


def tower_camera_board_mm():
    """The tower camera's centre in the board frame (mm; board +Z is down, the table at about z = 0)."""
    T = np.eye(4)
    T[:3] = StationRays().tower
    return np.linalg.inv(T)[:3, 3]


def tower_behind_board():
    """Unit vector along the table pointing behind the tower camera (opposite to where it looks)."""
    T = np.eye(4)
    T[:3] = StationRays().tower
    look = np.linalg.inv(T)[:3, 2]
    flat = np.array([-look[0], -look[1], 0.0])
    return flat / np.linalg.norm(flat)


@lru_cache(maxsize=1)
def tower_body():
    """The tower: a pole from the table up to the tower camera, and the camera's head (board frame, mm).
    Capsules only: its size and place are estimates, so it has no surface points, and the pole is covered
    both under the camera and TOWER_POLE_BEHIND_MM behind it."""
    head = tower_camera_board_mm()
    foot = np.array([head[0], head[1], 0.0])
    back = tower_behind_board() * TOWER_POLE_BEHIND_MM
    return Body("tower", ["pole", "pole", "head"], np.array([foot, foot + back, head]),
                np.array([head, head + back, head]),
                np.array([TOWER_POLE_RADIUS_MM, TOWER_POLE_RADIUS_MM, TOWER_HEAD_RADIUS_MM]))


# -- fitting (offline: needs MuJoCo) -------------------------------------------------------------------

MAX_RADIUS_M = .016           # split a part into more capsules until each is at most this thick
COVER_PAD_M = .0015           # added to every radius: covers the mesh between the fitted samples
JAW_CUT_M = -.045             # gripper link: below this (toward the tips) is the fixed jaw, above it the hand


def _fit_capsule(points):
    """A capsule that encloses all points: axis along their main direction, ends pulled in to the
    shortest enclosing length."""
    c = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    axis = vt[0]
    t = (points - c) @ axis
    best = None
    for pull in np.linspace(0, 1, 11):
        inset = pull * (t.max() - t.min()) / 2
        a, b = c + (t.min() + inset) * axis, c + (t.max() - inset) * axis
        r = float(point_segment_gaps(points, a, b).max())
        volume = np.pi * r * r * np.linalg.norm(b - a) + 4 / 3 * np.pi * r ** 3
        if best is None or volume < best[0]:
            best = (volume, a, b, r)
    return best[1], best[2], best[3]


def _kmeans(points, k, rounds=30):
    """Deterministic k-means (farthest-point start)."""
    centres = [points[np.argmax(np.linalg.norm(points - points.mean(0), axis=1))]]
    while len(centres) < k:
        d = np.min([np.linalg.norm(points - c, axis=1) for c in centres], axis=0)
        centres.append(points[np.argmax(d)])
    centres = np.array(centres)
    for _ in range(rounds):
        label = np.argmin(np.linalg.norm(points[:, None] - centres[None], axis=2), axis=1)
        centres = np.array([points[label == i].mean(0) if np.any(label == i) else centres[i] for i in range(k)])
    return label


def _cover(points, part, max_k=10):
    for k in range(1, max_k + 1):
        label = _kmeans(points, k) if k > 1 else np.zeros(len(points), int)
        caps = [_fit_capsule(points[label == i]) for i in range(k) if np.sum(label == i) >= 4]
        if max(c[2] for c in caps) <= MAX_RADIUS_M or k == max_k:
            return [dict(part=part, a=np.round(a, 5).tolist(), b=np.round(b, 5).tolist(), r=round(r + COVER_PAD_M, 5))
                    for a, b, r in caps]


def _thin(points, pitch):
    """One point per cube of this size."""
    keys = np.floor(points / pitch).astype(np.int64)
    _, keep = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(keep)]


def make_shapes(path=SHAPES, points_path=POINTS, fit_points=6000, dense_points=60000):
    """Fit the link capsules to the SO-101 model's part meshes (visual and collision), spread surface points
    over them, and save both."""
    import mujoco as mj
    from sim_assets.twin import build_twin_model

    model, _ = build_twin_model([])
    rng = np.random.default_rng(0)

    def surface(body, n):
        """n points spread over the body's mesh surfaces (area-weighted), plus every vertex, in its frame."""
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
        verts, areas, tris = [], [], []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] != bid or model.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mesh = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mesh]: model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            f = model.mesh_face[model.mesh_faceadr[mesh]: model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]]
            R = np.zeros(9)
            mj.mju_quat2Mat(R, model.geom_quat[g])
            v = np.asarray(v, float) @ R.reshape(3, 3).T + model.geom_pos[g]
            verts.append(v)
            t = v[f]
            tris.append(t)
            areas.append(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2)
        tris, areas = np.vstack(tris), np.concatenate(areas)
        pick = rng.choice(len(tris), n, p=areas / areas.sum())
        u, w = rng.random((2, n))
        flip = u + w > 1
        u, w = np.where(flip, 1 - u, u), np.where(flip, 1 - w, w)
        t = tris[pick]
        return np.vstack([t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + w[:, None] * (t[:, 2] - t[:, 0])] + verts)

    bodies = {link: f"right_{link}" for link in ("base",) + LINKS}
    bodies["moving_jaw"] = "right_moving_jaw_so101_v1"
    capsules, clouds, pad = {}, {}, 0.0
    for link, name in bodies.items():
        fit, dense = surface(name, fit_points), surface(name, dense_points)
        if link == "gripper":
            capsules[link] = _cover(fit[fit[:, 2] > JAW_CUT_M], "hand") + _cover(fit[fit[:, 2] <= JAW_CUT_M], "fixed_jaw")
        else:
            capsules[link] = _cover(fit, link)
        kept = _thin(dense, PITCH_MM / 1000)
        A = np.array([c["a"] for c in capsules[link]])
        B = np.array([c["b"] for c in capsules[link]])
        r = np.array([c["r"] for c in capsules[link]])
        inside = np.array([point_segment_gaps(kept, a, b) - rr for a, b, rr in zip(A, B, r)])
        clouds[f"{link}_pts"] = kept.astype(np.float32)
        clouds[f"{link}_cap"] = np.argmin(inside, axis=0).astype(np.int16)
        # How far the surface can lie from its nearest kept point (a sample of the dense points).
        probe = dense[rng.choice(len(dense), 3000, replace=False)]
        far = max(np.sqrt(np.min(np.sum((probe[k:k + 300, None] - kept[None]) ** 2, axis=2), axis=1)).max()
                  for k in range(0, len(probe), 300))
        pad = max(pad, float(far) * 1000)
    jaw = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "right_moving_jaw_so101_v1")
    R = np.zeros(9)
    mj.mju_quat2Mat(R, model.body_quat[jaw])
    data = dict(source="sim_assets/robotstudio_so101 meshes via sim_assets.twin.build_twin_model; motion.body.make_shapes",
                units="metres, each capsule in its link's frame", pad_mm=round(pad, 2),
                moving_jaw_frame=dict(pos=np.round(model.body_pos[jaw], 6).tolist(),
                                      rot=np.round(R.reshape(3, 3), 8).tolist()),
                capsules=capsules)
    Path(path).write_text(json.dumps(data, indent=1))
    np.savez_compressed(points_path, **clouds)
    shapes.cache_clear()
    return data
