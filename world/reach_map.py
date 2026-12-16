"""Where each hand can put its gripper, and from which directions.

A ReachMap is a 10 mm voxel grid over the station frame, one per hand. A voxel
is reachable when some collision-free joint configuration puts the hand's
gripperframe site inside it. Each voxel keeps a 26-bit mask of approach
directions: the tool-forward vector (the way the fingers point) binned to the
nearest of the 26 directions of a cube's faces, edges and corners. "down"
means the fingers point straight down, within about 22 degrees.

How a map is built, per hand (all in simulation, offline):
1. Draw seeded, uniform joint configurations for the five arm joints. The jaw is
   held at the ready opening and the other arm is folded at rest.
2. Run mj_kinematics on a scratch MjData and reject a configuration when
   mj_collision finds this arm touching the table, the base plate or tower, the
   other arm, or itself (contacts inside the gripper assembly are ignored).
3. Shoulder pan only rotates the arm about a vertical axis. The table top (made
   unbounded in the scratch copy) and the arm's own links look the same at
   every pan angle, so each accepted configuration is also valid at other pan
   angles unless it would hit the base plate, tower or other arm there. Those
   are checked with bounding spheres against bounding boxes (conservative), and
   the surviving pan copies are added by exact rotation.
4. Bin the site into voxels with an approach bit, then erode by one voxel so a
   voxel counts only when its six face neighbours were also reached. The table
   side is not eroded: the table is a hard floor, not a sampling edge.

The map is cached as .cache/reach-<fingerprint>.npz in the repository. The
fingerprint covers the arms, the static station geometry and the build
parameters, not the objects on the table, so every scene shares one map.

Queries take millimetres in the station frame and return SkillResult dicts.
"""

import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time

import mujoco as mj
import numpy as np

from harness.contracts import HANDS, check_hand, failure, success, to_mm
from sim_assets.live_sim import READY
from motion.arm_index import ArmIndex
from sim_assets.mujoco_station import FOLDED


VERSION = 1                # bump when the build method changes, so old caches are not reused
VOXEL_M = .010
SAMPLES = 300_000          # seeded joint configurations per hand
SEED = 20261210
PAN_STEP_MM = 5.          # spacing of the pan copies along each site's arc
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"

# Collision classes in the scratch model (contype / conaffinity bits).
_WORLD, _LINK, _OTHER, _ASSEMBLY = 1, 2, 4, 8
_HITS = _WORLD | _LINK | _OTHER

_VECTORS = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)], dtype=float)
DIRECTIONS = _VECTORS / np.linalg.norm(_VECTORS, axis=1, keepdims=True)


def _direction_name(vector):
    name = "".join(f"{'+' if c > 0 else '-'}{axis}" for c, axis in zip(vector, "xyz") if c)
    return {"-z": "down", "+z": "up"}.get(name, name)


DIRECTION_NAMES = tuple(_direction_name(v) for v in _VECTORS)
_ALIASES = {"-z": "down", "+z": "up"}


def other_hand(hand):
    check_hand(hand)
    return next(h for h in HANDS if h != hand)


def direction_bit(approach):
    """The bit index for an approach given as a name ("down", "+x-z") or a 3-vector."""
    if isinstance(approach, str):
        name = _ALIASES.get(approach.strip().lower(), approach.strip().lower())
        if name not in DIRECTION_NAMES:
            raise ValueError(f"Unknown approach {approach!r}; use 'down', 'up' or signed axes such as '+x-z'.")
        return DIRECTION_NAMES.index(name)
    vector = np.asarray(approach, dtype=float)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)) or not np.linalg.norm(vector):
        raise ValueError("An approach vector needs three finite numbers, not all zero.")
    return int(np.argmax(DIRECTIONS @ (vector/np.linalg.norm(vector))))


def _nearest_bits(forward):
    with np.errstate(all="ignore"):   # Accelerate matmul can raise spurious FP flags
        return np.argmax(forward @ DIRECTIONS.T.astype(forward.dtype), axis=1)


def bare_station_model():
    """The two arms on the station table, with nothing on it."""
    from sim_assets.scene import build_model
    return build_model(objects=lambda world: None)


def table_top_m(model):
    table = model.geom("table").id
    return float(model.geom_pos[table, 2] + model.geom_size[table, 2])


def _collision_geoms(model):
    return np.flatnonzero((model.geom_contype != 0) | (model.geom_conaffinity != 0))


def fingerprint(model, params):
    """A hash of everything the map depends on: arm kinematics and collision
    shapes, the static station geometry, and the build parameters."""
    arms = [ArmIndex(model, hand) for hand in HANDS]
    owner = {}
    for arm in arms:
        for body in range(model.nbody):
            if arm.owns_body(body):
                owner[body] = arm.hand
    digest = hashlib.sha256(json.dumps(dict(version=VERSION, **params), sort_keys=True).encode())
    for body in sorted(owner):
        for array in (model.body_pos[body], model.body_quat[body]):
            digest.update(np.round(array, 9).tobytes())
    for arm in arms:
        for array in (model.jnt_range[arm.joints], model.jnt_axis[arm.joints], model.jnt_pos[arm.joints],
                      model.site_pos[arm.site], model.site_quat[arm.site]):
            digest.update(np.round(array, 9).tobytes())
    for geom in _collision_geoms(model):
        body = model.geom_bodyid[geom]
        if body != 0 and body not in owner:
            continue    # free objects and mocap bodies do not shape the map
        digest.update(f"{owner.get(body, 'world')}:{model.body(body).name}:{model.geom_type[geom]}".encode())
        for array in (model.geom_size[geom], model.geom_pos[geom], model.geom_quat[geom]):
            digest.update(np.round(array, 9).tobytes())
        mesh = model.geom_dataid[geom]
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_MESH and mesh >= 0:
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            digest.update(np.round(model.mesh_vert[start:start+count], 7).tobytes())
    return digest.hexdigest()[:16]


class _Scratch:
    """A private model copy where contacts mean exactly 'this configuration is not allowed'."""

    def __init__(self, model, hand):
        self.model = m = copy.deepcopy(model)
        self.arm = ArmIndex(m, hand)
        other = ArmIndex(m, other_hand(hand))
        assembly = {b for b in range(m.nbody) if self._below(m, b, self.arm.gripper_body)}
        table = m.geom("table").id
        arm_geoms, obstacles = [], []
        for geom in _collision_geoms(m):
            body = m.geom_bodyid[geom]
            if self.arm.owns_body(body):
                kind = (_ASSEMBLY if body in assembly else _LINK), _HITS
                arm_geoms.append(geom)
            elif other.owns_body(body):
                kind = _OTHER, 0
                obstacles.append(geom)
            elif body == 0:
                kind = _WORLD, 0
                if geom != table and m.geom_type[geom] != mj.mjtGeom.mjGEOM_PLANE:
                    obstacles.append(geom)
            else:
                kind = 0, 0
            m.geom_contype[geom], m.geom_conaffinity[geom] = kind
        # The table top becomes an unbounded slab at the arm's scale, so a table
        # contact does not depend on the pan angle.
        m.geom_size[table, :2] = 3.
        m.geom_rbound[table] = float(np.linalg.norm(m.geom_size[table]))
        m.geom_aabb[table] = [0, 0, 0, *m.geom_size[table]]
        self.data = d = mj.MjData(m)
        d.qpos[other.qpos] = FOLDED
        d.qpos[self.arm.qpos] = READY
        mj.mj_kinematics(m, d)
        self.arm_geoms = np.array(arm_geoms)
        self.radius = m.geom_rbound[self.arm_geoms].copy()
        pan = self.arm.joints[0]
        self.pan_xy = d.xanchor[pan, :2].copy()
        self.pan_sign = float(np.sign(d.xaxis[pan, 2]))
        if abs(d.xaxis[pan, 2]) < 1 - 1e-9:
            raise ValueError("The pan copies assume a vertical shoulder-pan axis.")
        # Obstacles that matter at some pan angle: anything above the table top.
        boxes = [self._world_box(m, d, g) for g in obstacles]
        boxes = np.array([box for box in boxes if box[1][2] > table_top_m(model)]).reshape(-1, 2, 3)
        self.box_lo, self.box_hi = boxes[:, 0], boxes[:, 1]
        self.box_r = np.array([self._radial_range(self.pan_xy, lo, hi) for lo, hi in boxes]).reshape(-1, 2)

    @staticmethod
    def _below(model, body, ancestor):
        while body > 0:
            if body == ancestor:
                return True
            body = model.body_parentid[body]
        return False

    @staticmethod
    def _world_box(model, data, geom):
        center, half = model.geom_aabb[geom, :3], model.geom_aabb[geom, 3:]
        corners = center + half*np.array(list(itertools.product((-1, 1), repeat=3)))
        world = data.geom_xpos[geom] + corners @ data.geom_xmat[geom].reshape(3, 3).T
        return world.min(0), world.max(0)

    @staticmethod
    def _radial_range(axis_xy, lo, hi):
        nearest = np.clip(axis_xy, lo[:2], hi[:2])
        corners = np.array(list(itertools.product((lo[0], hi[0]), (lo[1], hi[1]))))
        return np.linalg.norm(nearest-axis_xy), np.linalg.norm(corners-axis_xy, axis=1).max()

    def blocked_copies(self, centers, cos_a, sin_a):
        """True where a pan copy might touch the base plate, tower or other arm.

        centers: (n, G, 3) arm geom centres at the sampled pan; cos_a, sin_a:
        (n, K) cosines and sines of each copy's rotation about +z. Each geom is
        bounded by its sphere and each obstacle by its box grown by that radius,
        so the test can only over-block.
        """
        blocked = np.zeros(cos_a.shape, bool)
        if not len(self.box_lo):
            return blocked
        rel = centers[..., :2]-self.pan_xy
        r = np.hypot(rel[..., 0], rel[..., 1])[..., None]
        z = centers[..., 2:3]
        rho = self.radius[None, :, None]
        # Rotation keeps radius and height, so only pairs whose radius and height
        # ranges overlap can ever touch. Only those are rotated and tested.
        near = ((z-rho <= self.box_hi[:, 2]) & (z+rho >= self.box_lo[:, 2])
                & (r-rho <= self.box_r[:, 1]) & (r+rho >= self.box_r[:, 0]))
        i, g, o = np.nonzero(near)
        if not len(i):
            return blocked
        dx, dy = rel[i, g, 0, None], rel[i, g, 1, None]
        c, s = cos_a[i], sin_a[i]
        x, y = c*dx - s*dy, s*dx + c*dy
        pad = self.radius[g, None]
        lo, hi = self.box_lo[o, :2]-self.pan_xy, self.box_hi[o, :2]-self.pan_xy
        hit = ((x >= lo[:, 0, None]-pad) & (x <= hi[:, 0, None]+pad)
               & (y >= lo[:, 1, None]-pad) & (y <= hi[:, 1, None]+pad))
        rows, starts = np.unique(i, return_index=True)      # np.nonzero keeps i sorted
        blocked[rows] = np.logical_or.reduceat(hit, starts, axis=0)
        return blocked


class _Grid:
    def __init__(self, origin_m, shape, voxel_m=VOXEL_M):
        self.origin = np.asarray(origin_m, float)
        self.shape = tuple(int(n) for n in shape)
        self.voxel = float(voxel_m)

    def index(self, points):
        idx = np.floor((points-self.origin)/self.voxel).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < self.shape), axis=1)
        return idx, inside


def _grid_for(model, scratch_by_hand, reach_m):
    """A grid symmetric about x = 0 with its floor on the table top."""
    lo = np.array([math.inf]*2)
    hi = -lo
    for scratch in scratch_by_hand.values():
        lo = np.minimum(lo, scratch.pan_xy-reach_m)
        hi = np.maximum(hi, scratch.pan_xy+reach_m)
    half_x = math.ceil(max(abs(lo[0]), abs(hi[0]))/VOXEL_M)
    y0, y1 = math.floor(lo[1]/VOXEL_M), math.ceil(hi[1]/VOXEL_M)
    z0 = table_top_m(model)
    top = max(s.data.xanchor[s.arm.joints[0], 2] for s in scratch_by_hand.values()) + reach_m
    nz = math.ceil((top-z0)/VOXEL_M)
    return _Grid((-half_x*VOXEL_M, y0*VOXEL_M, z0), (2*half_x, y1-y0, nz))


def _reach_radius(scratch, rng, count=4000):
    """Largest distance from the pan axis to the site over random configurations, plus margin."""
    m, d, arm = scratch.model, scratch.data, scratch.arm
    lo, hi = arm.limits[:5, 0], arm.limits[:5, 1]
    best = 0.
    for q in rng.uniform(lo, hi, (count, 5)):
        d.qpos[arm.qpos[:5]] = q
        mj.mj_kinematics(m, d)
        best = max(best, float(np.linalg.norm(d.site_xpos[arm.site]-np.r_[scratch.pan_xy, d.xanchor[arm.joints[0], 2]])))
    return best + 3*VOXEL_M


def _shift(mask, axis, step, edge_fill):
    out = np.empty_like(mask)
    src, dst, fill = [slice(None)]*3, [slice(None)]*3, [slice(None)]*3
    if step > 0:
        src[axis], dst[axis], fill[axis] = slice(0, -step), slice(step, None), slice(0, step)
    else:
        src[axis], dst[axis], fill[axis] = slice(-step, None), slice(0, step), slice(step, None)
    out[tuple(dst)] = mask[tuple(src)]
    out[tuple(fill)] = mask[tuple(fill)] if edge_fill else 0
    return out


def erode(mask, keep_floor=True):
    """Bitwise erosion by one voxel over the six face neighbours.

    With keep_floor, the neighbour below the lowest layer (under the table top)
    counts as the voxel itself, so the table side is not eroded.
    """
    out = mask.copy()
    for axis in range(3):
        for step in (1, -1):
            # A shift of +1 along z brings in the neighbour below; at z = 0 that is under the table.
            out &= _shift(mask, axis, step, edge_fill=keep_floor and axis == 2 and step == 1)
    return out


def _sample_hand(scratch, grid, samples, seed, pan_step_m, chunk=5_000):
    """Accepted configurations and their pan copies, binned into an approach mask grid."""
    m, d, arm = scratch.model, scratch.data, scratch.arm
    rng = np.random.default_rng([seed, HANDS.index(arm.hand)])
    lo, hi = arm.limits[:5, 0], arm.limits[:5, 1]
    configs = lo + rng.random((samples, 5))*(hi-lo)
    hits = np.zeros((int(np.prod(grid.shape)), len(DIRECTIONS)), bool)
    adr, site, gripper = arm.qpos[:5], arm.site, arm.gripper_body
    qpos, site_xpos, xmat, geom_xpos = d.qpos, d.site_xpos, d.xmat, d.geom_xpos
    kinematics, collision, geoms = mj.mj_kinematics, mj.mj_collision, scratch.arm_geoms
    accepted = points = 0
    for start in range(0, samples, chunk):
        batch = configs[start:start+chunk]
        n = len(batch)
        keep = np.zeros(n, bool)
        sites, axes, centers = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, len(geoms), 3))
        for i in range(n):
            qpos[adr] = batch[i]
            kinematics(m, d)
            collision(m, d)
            if d.ncon:
                continue
            keep[i] = True
            sites[i] = site_xpos[site]
            axes[i] = xmat[gripper, 2::3]
            centers[i] = geom_xpos[geoms]
        sites, forward, centers, pan = sites[keep], -axes[keep], centers[keep], batch[keep, 0]
        accepted += len(sites)
        # Pan copies spaced about pan_step_m apart along each site's arc, over
        # the whole pan range, with one random phase per configuration.
        span = hi[0]-lo[0]
        radius = np.linalg.norm(sites[:, :2]-scratch.pan_xy, axis=1)
        counts = np.maximum(np.ceil(radius*span/pan_step_m), 1).astype(int)
        slots = np.arange(counts.max())[None]
        targets = lo[0] + (slots+rng.random((len(sites), 1)))/counts[:, None]*span
        angles = scratch.pan_sign*(targets-pan[:, None])
        cos_a, sin_a = np.cos(angles), np.sin(angles)
        good = (slots < counts[:, None]) & ~scratch.blocked_copies(centers, cos_a, sin_a)
        rows, cols = np.nonzero(good)
        c, s = cos_a[rows, cols], sin_a[rows, cols]
        rel = sites[rows, :2]-scratch.pan_xy
        copy_sites = np.column_stack([scratch.pan_xy[0] + c*rel[:, 0]-s*rel[:, 1],
                                      scratch.pan_xy[1] + s*rel[:, 0]+c*rel[:, 1], sites[rows, 2]])
        f = forward[rows]
        copy_forward = np.column_stack([c*f[:, 0]-s*f[:, 1], s*f[:, 0]+c*f[:, 1], f[:, 2]])
        all_sites = np.concatenate([sites, copy_sites])
        all_forward = np.concatenate([forward, copy_forward])
        points += len(all_sites)
        idx, inside = grid.index(all_sites)
        hits[np.ravel_multi_index(idx[inside].T, grid.shape), _nearest_bits(all_forward[inside])] = True
    mask = np.zeros(len(hits), np.uint32)
    for bit in range(hits.shape[1]):
        mask |= hits[:, bit].astype(np.uint32) << np.uint32(bit)
    stats = dict(samples=samples, accepted=int(accepted), points=int(points))
    return mask.reshape(grid.shape), stats


class ReachMap:
    """Per-hand voxel maps of reachable gripper positions and approach directions."""

    def __init__(self, masks, origin_m, voxel_m, fingerprint_hex, info):
        self.masks = {hand: np.asarray(masks[hand], np.uint32) for hand in HANDS}
        self.grid = _Grid(origin_m, self.masks[HANDS[0]].shape, voxel_m)
        self.fingerprint = fingerprint_hex
        self.info = info
        self._boundary = {}

    # ----- building and caching -------------------------------------------------

    @staticmethod
    def params(samples=SAMPLES, seed=SEED, pan_step_mm=PAN_STEP_MM):
        return dict(samples=int(samples), seed=int(seed), pan_step_mm=float(pan_step_mm), voxel_m=VOXEL_M,
                    jaw_rad=float(READY[5]), other_arm_q_rad=[float(v) for v in FOLDED], erosion="6-face, table side kept")

    @classmethod
    def build(cls, model=None, **params):
        model = bare_station_model() if model is None else model
        params = cls.params(**params)
        scratch = {hand: _Scratch(model, hand) for hand in HANDS}
        rng = np.random.default_rng(params["seed"])
        reach = max(_reach_radius(s, rng) for s in scratch.values())
        grid = _grid_for(model, scratch, reach)
        masks, info = {}, dict(params=params, hands={})
        for hand in HANDS:
            started = time.perf_counter()
            raw, stats = _sample_hand(scratch[hand], grid, params["samples"], params["seed"],
                                      params["pan_step_mm"]/1000)
            masks[hand] = erode(raw)
            stats.update(build_s=round(time.perf_counter()-started, 2), raw_voxels=int((raw != 0).sum()),
                         voxels=int((masks[hand] != 0).sum()))
            info["hands"][hand] = stats
        masks, origin = cls._crop(masks, grid)
        return cls(masks, origin, VOXEL_M, fingerprint(model, params), info)

    @staticmethod
    def _crop(masks, grid):
        """Trim empty margins, keeping x symmetric about 0 and the floor on the table."""
        occupied = np.any([masks[h] != 0 for h in HANDS], axis=0)
        if not occupied.any():
            return masks, grid.origin
        xs, ys, zs = (np.flatnonzero(occupied.any(axis=tuple(a for a in range(3) if a != k))) for k in range(3))
        half = grid.shape[0]//2
        span = min(max(half-xs[0], xs[-1]+1-half) + 1, half)
        x = slice(half-span, half+span)
        y = slice(max(ys[0]-1, 0), min(ys[-1]+2, grid.shape[1]))
        z = slice(0, min(zs[-1]+2, grid.shape[2]))
        origin = grid.origin + grid.voxel*np.array([x.start, y.start, 0])
        return {h: np.ascontiguousarray(masks[h][x, y, z]) for h in HANDS}, origin

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".npz")
        os.close(handle)
        try:
            np.savez_compressed(temporary, origin_m=self.grid.origin, voxel_m=self.grid.voxel,
                                fingerprint=self.fingerprint, info=json.dumps(self.info),
                                **{f"mask_{h}": self.masks[h] for h in HANDS})
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            return cls({h: saved[f"mask_{h}"] for h in HANDS}, saved["origin_m"], float(saved["voxel_m"]),
                       str(saved["fingerprint"]), json.loads(str(saved["info"])))

    @classmethod
    def cache_path(cls, model=None, cache_dir=CACHE_DIR, **params):
        model = bare_station_model() if model is None else model
        return Path(cache_dir) / f"reach-{fingerprint(model, cls.params(**params))}.npz"

    @classmethod
    def load_or_build(cls, model=None, cache_dir=CACHE_DIR, **params):
        """The cached map for this model, building and caching it if needed."""
        model = bare_station_model() if model is None else model
        path = cls.cache_path(model, cache_dir, **params)
        if path.is_file():
            try:
                return cls.load(path)
            except (OSError, ValueError, KeyError):
                pass    # a damaged cache file is rebuilt below
        reach_map = cls.build(model, **params)
        reach_map.save(path)
        return reach_map

    # ----- queries ----------------------------------------------------------------

    @staticmethod
    def _point(xyz_mm):
        point = [float(v) for v in xyz_mm]
        if len(point) != 3 or not all(map(math.isfinite, point)):
            raise ValueError("xyz_mm must be three finite numbers.")
        return point

    def _voxel(self, xyz_mm):
        g = self.grid
        index = tuple(int(math.floor((v/1000-o)/g.voxel)) for v, o in zip(self._point(xyz_mm), g.origin))
        if all(0 <= i < n for i, n in zip(index, g.shape)):
            return index
        return None

    def mask_at(self, hand, xyz_mm):
        check_hand(hand)
        index = self._voxel(xyz_mm)
        return 0 if index is None else int(self.masks[hand][index])

    def approaches(self, hand, xyz_mm):
        """Names of the approach directions the hand has at this point."""
        mask = self.mask_at(hand, xyz_mm)
        return [name for bit, name in enumerate(DIRECTION_NAMES) if mask >> bit & 1]

    def _selection(self, hand, bit):
        mask = self.masks[hand]
        return mask != 0 if bit is None else (mask >> np.uint32(bit) & 1).astype(bool)

    def _boundary_points(self, hand, bit):
        key = hand, bit
        if key not in self._boundary:
            selected = self._selection(hand, bit)
            interior = erode(selected, keep_floor=False)
            idx = np.argwhere(selected & ~interior)
            self._boundary[key] = self.grid.origin + (idx+.5)*self.grid.voxel
        return self._boundary[key]

    def nearest(self, hand, xyz_mm, approach=None):
        """The nearest reachable voxel centre (mm) and its distance (mm), or (None, None)."""
        check_hand(hand)
        bit = None if approach is None else direction_bit(approach)
        points = self._boundary_points(hand, bit)
        if not len(points):
            return None, None
        target = np.asarray(self._point(xyz_mm))/1000
        distance = ((points-target)**2).sum(1)
        best = int(np.argmin(distance))
        return to_mm(points[best]), round(1000*math.sqrt(float(distance[best])), 1)

    def can_reach(self, hand, xyz_mm, approach=None):
        """Whether `hand` can put its gripperframe site at xyz_mm, from `approach` if given.

        approach is None (any direction), a name such as "down" or "+x-z", or a
        3-vector along which the fingers point. A failure carries the nearest
        reachable point and its distance.
        """
        check_hand(hand)
        point = self._point(xyz_mm)
        bit = None if approach is None else direction_bit(approach)
        label = "any" if bit is None else DIRECTION_NAMES[bit]
        mask = self.mask_at(hand, point)
        if mask if bit is None else mask >> bit & 1:
            return success(hand=hand, xyz_mm=point, approach=label)
        nearest_mm, distance_mm = self.nearest(hand, point, None if bit is None else label)
        where = ", ".join(f"{v:.0f}" for v in point)
        how = "" if bit is None else f" with the fingers pointing {label}"
        if nearest_mm is None:
            sentence = f"The {hand} hand cannot put its gripper at [{where}] mm{how}, or anywhere else that way."
        else:
            sentence = (f"The {hand} hand cannot put its gripper at [{where}] mm{how}; the nearest point it can "
                        f"reach that way is {distance_mm:.0f} mm away.")
        return failure("unreachable", sentence, hand=hand, xyz_mm=point, approach=label,
                       nearest_mm=nearest_mm, distance_mm=distance_mm)

    def reachable_by(self, xyz_mm, approach=None):
        """The hands that can reach xyz_mm (from `approach` if given)."""
        bit = None if approach is None else direction_bit(approach)
        hands = []
        for hand in HANDS:
            mask = self.mask_at(hand, xyz_mm)
            if mask if bit is None else mask >> bit & 1:
                hands.append(hand)
        return hands

    # ----- plain-language summary ---------------------------------------------------

    def summary(self, hand, pan_axis_mm=None, heights_above_table_mm=(5, 25, 55, 105, 155)):
        """The reach envelope in numbers and one sentence a planner can read (millimetres).

        For each height above the table: the area the hand covers pointing
        straight down, its x span, and the stretches of y it covers straight
        ahead of its shoulder (the line x = pan axis x).
        """
        check_hand(hand)
        g, mask = self.grid, self.masks[hand]
        size_mm = 1000*g.voxel
        centers = [np.round(1000*(g.origin[k] + (np.arange(n)+.5)*g.voxel)) for k, n in enumerate(g.shape)]
        any_reach, down = mask != 0, self._selection(hand, direction_bit("down"))
        column = None if pan_axis_mm is None else int(math.floor((pan_axis_mm[0]/1000-g.origin[0])/g.voxel))
        layers = []
        for height in heights_above_table_mm:
            k = int(height//size_mm)
            if not 0 <= k < g.shape[2]:
                continue
            plane = down[:, :, k]
            entry = dict(above_table_mm=round(float(centers[2][k]-1000*g.origin[2])),
                         area_cm2=round(float(plane.sum())*(size_mm/10)**2))
            if plane.any():
                xs = np.flatnonzero(plane.any(axis=1))
                entry["x_mm"] = [float(centers[0][xs[0]]), float(centers[0][xs[-1]])]
            if column is not None:
                entry["ahead_y_mm"] = _runs(plane[column], centers[1])
            layers.append(entry)
        heights = np.flatnonzero(any_reach.any((0, 1)))
        result = dict(hand=hand, volume_l=round(float(any_reach.sum())*size_mm**3/1e6, 1),
                      max_height_mm=float(centers[2][heights[-1]]) if len(heights) else None,
                      straight_down=layers)
        if column is not None:
            ahead = np.flatnonzero(any_reach[column].any(axis=1))
            result["any_approach_ahead_y_mm"] = [float(centers[1][ahead[0]]), float(centers[1][ahead[-1]])] if len(ahead) else None
        result["sentence"] = _summary_sentence(result, pan_axis_mm)
        return result


def _runs(row, centers_mm):
    """Contiguous stretches of a boolean row, as [first, last] voxel centres."""
    idx = np.flatnonzero(row)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts, ends = np.r_[idx[0], idx[breaks+1]], np.r_[idx[breaks], idx[-1]]
    return [[float(centers_mm[a]), float(centers_mm[b])] for a, b in zip(starts, ends)]


def _summary_sentence(summary, pan_axis_mm):
    hand = summary["hand"]
    parts = []
    for layer in summary["straight_down"]:
        stretches = layer.get("ahead_y_mm") or []
        if not stretches:
            continue
        longest = max(stretches, key=lambda run: run[1]-run[0])
        parts.append(f"{layer['above_table_mm']:.0f} mm above the table from y = {longest[0]:.0f} to {longest[1]:.0f} mm")
    text = f"Pointing straight down, the {hand} hand reaches"
    if pan_axis_mm is not None and parts:
        text += f" straight ahead of its shoulder (x = {pan_axis_mm[0]:.0f} mm) " + "; ".join(parts) + "."
    else:
        text += " the areas listed by height."
    text += f" With any approach it reaches up to {summary['max_height_mm']:.0f} mm high."
    return text
