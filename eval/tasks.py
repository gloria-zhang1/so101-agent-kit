"""Sampled evaluation tasks.

`TaskSpec.sample(rng)` returns `(scene, instruction, goal)`:
- scene is a sim_assets.objects.SceneSpec with opaque shuffled ids ("o4", "z7")
  and random colour labels, 1-2 distractors and poses in a conservative band;
- instruction names objects and zones by label only, never by id;
- goal is a JSON-ready dict the grader (eval.ladder) checks against MjData.

Each spec states which ladder stages it requires and, in words, its loose and
strict goals. eval.ladder holds the code that checks them.
"""

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from sim_assets.objects import BoxSpec, RegionSpec, SceneSpec, resting_center


# Object centres are sampled inside this band (metres, station frame).
X_BAND = (-.20, .20)
Y_BAND = (.20, .33)
CLEARANCE_M = .03          # free space kept between sampled footprints
PUSH_DISTANCE_MM = 50.

COLOURS = {
    "red": (.80, .18, .16, 1), "orange": (.93, .50, .13, 1), "yellow": (.93, .80, .18, 1),
    "green": (.20, .62, .30, 1), "teal": (.10, .60, .60, 1), "blue": (.18, .36, .80, 1),
    "purple": (.50, .28, .70, 1), "pink": (.92, .50, .68, 1), "brown": (.50, .33, .20, 1),
    "white": (.92, .92, .90, 1), "black": (.10, .10, .12, 1), "grey": (.55, .56, .58, 1),
}

DIRECTIONS = {
    (1, 0): "to the right (+X)",
    (-1, 0): "to the left (-X)",
    (0, 1): "away from the arms (+Y)",
    (0, -1): "toward the arms (-Y)",
}


@dataclass(frozen=True)
class TaskSpec:
    """One task family. Stages are numbered as in eval.ladder.STAGES."""

    name: str
    required_stages: tuple
    goal_loose: str
    goal_strict: str
    budget_s: float
    sampler: Callable

    def sample(self, rng):
        """(SceneSpec, instruction, goal) for one episode."""
        return self.sampler(rng)


# ---------------------------------------------------------------- geometry

@dataclass(frozen=True)
class _Rect:
    """A footprint on the table: centre, half lengths along its own axes, yaw."""

    cx: float
    cy: float
    hx: float
    hy: float
    yaw: float = 0.

    def axes(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c, s]), np.array([-s, c])

    def corners(self):
        u, v = self.axes()
        centre = np.array([self.cx, self.cy])
        return [centre + a*self.hx*u + b*self.hy*v for a in (-1, 1) for b in (-1, 1)]


def _overlap(a, b, margin=0.):
    """Separating-axis test for two footprints, each grown by margin/2."""
    grow = margin/2
    ca, cb = a.corners(), b.corners()
    for axis in (*a.axes(), *b.axes()):
        pa = [float(p @ axis) for p in ca]
        pb = [float(p @ axis) for p in cb]
        if min(pa) - grow > max(pb) + grow or min(pb) - grow > max(pa) + grow:
            return False
    return True


def _footprint(xy, size, yaw):
    return _Rect(float(xy[0]), float(xy[1]), size[0]/2, size[1]/2, float(yaw))


def _segment_rect(start, end, half_width, extend=0.):
    """A rectangle swept from start to end (xy), grown by `extend` past both ends."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    delta = end - start
    length = float(np.linalg.norm(delta))
    yaw = math.atan2(delta[1], delta[0]) if length > 1e-9 else 0.
    mid = (start + end)/2
    return _Rect(float(mid[0]), float(mid[1]), length/2 + extend, half_width, yaw)


def _in_band(xy):
    return X_BAND[0] <= xy[0] <= X_BAND[1] and Y_BAND[0] <= xy[1] <= Y_BAND[1]


def _uniform_xy(rng):
    return np.array([rng.uniform(*X_BAND), rng.uniform(*Y_BAND)])


# ---------------------------------------------------------------- shared sampling

class _Draw:
    """Ids, colours and distractors for one scene, all drawn from one rng."""

    def __init__(self, rng):
        self.rng = rng
        self._object_numbers = [int(n) for n in rng.permutation(np.arange(1, 10))]
        self._region_numbers = [int(n) for n in rng.permutation(np.arange(1, 10))]
        self._colours = [str(c) for c in rng.permutation(sorted(COLOURS))]

    def object_id(self):
        return f"o{self._object_numbers.pop()}"

    def region_id(self):
        return f"z{self._region_numbers.pop()}"

    def colour(self):
        return self._colours.pop()

    def box(self, noun, size, xy, yaw, mass, below=None, friction=(1.0, .005, .0001)):
        colour = self.colour()
        return BoxSpec(self.object_id(), f"{colour} {noun}", tuple(float(v) for v in size),
                       resting_center(xy, size, below=below), yaw_rad=float(yaw), mass_kg=float(mass),
                       friction=friction, rgba=COLOURS[colour])

    def zone(self, xy, half, yaw=0.):
        colour = self.colour()
        return RegionSpec(self.region_id(), f"{colour} zone", (float(xy[0]), float(xy[1])),
                          (float(half[0]), float(half[1])), yaw_rad=float(yaw), rgba=COLOURS[colour])

    def block_size(self, low=.030, high=.045):
        side = self.rng.uniform(low, high)
        return tuple(float(side*k) for k in self.rng.uniform(.9, 1.1, 3))

    def place(self, size, keepouts, tries=300, inside=None):
        """A collision-free (xy, yaw) for a box of `size`, or None."""
        for _ in range(tries):
            xy = _uniform_xy(self.rng)
            yaw = self.rng.uniform(-math.pi/4, math.pi/4)
            rect = _footprint(xy, size, yaw)
            if inside is not None and not inside(rect):
                continue
            if not any(_overlap(rect, k, CLEARANCE_M) for k in keepouts):
                return xy, yaw, rect
        return None

    def distractors(self, keepouts):
        """One or two distractor blocks clear of every keep-out. At least one, or None."""
        wanted = int(self.rng.integers(1, 3))
        placed, keepouts = [], list(keepouts)
        for _ in range(wanted):
            size = self.block_size(.025, .050)
            spot = self.place(size, keepouts)
            if spot is None:
                break
            xy, yaw, rect = spot
            placed.append(self.box("block", size, xy, yaw, self.rng.uniform(.05, .10)))
            keepouts.append(rect)
        return placed or None


def _region_goal(region):
    return dict(id=region.id, label=region.label, center_m=list(region.center_m),
                half_size_m=list(region.half_size_m), yaw_rad=region.yaw_rad)


def _shuffled(rng, objects):
    order = rng.permutation(len(objects))
    return tuple(objects[i] for i in order)


def _retry(sampler):
    """Resample the whole scene until every object fits."""
    def sample(rng):
        for _ in range(200):
            result = sampler(rng)
            if result is not None:
                return result
        raise RuntimeError(f"{sampler.__name__} could not lay out a scene.")
    sample.__name__ = sampler.__name__
    return sample


# ---------------------------------------------------------------- task samplers

@_retry
def _touch_block(rng):
    draw = _Draw(rng)
    size = draw.block_size()
    xy, yaw, rect = draw.place(size, [])
    target = draw.box("block", size, xy, yaw, rng.uniform(.05, .10))
    others = draw.distractors([rect])
    if others is None:
        return None
    scene = SceneSpec("touch_block", objects=_shuffled(rng, [target, *others]))
    # The strict stage also needs the hand released and clear at the end, so the instruction says so:
    # the bench grades nothing the task does not state.
    return scene, f"Touch the {target.label}, then move your hand away from it.", dict(kind="touch", target=target.id)


@_retry
def _push_block(rng):
    draw = _Draw(rng)
    direction = list(DIRECTIONS)[int(rng.integers(len(DIRECTIONS)))]
    unit = np.array(direction, float)
    size = draw.block_size()
    distance = PUSH_DISTANCE_MM/1000
    spot = draw.place(size, [], inside=lambda r: _in_band(np.array([r.cx, r.cy]) + distance*unit))
    if spot is None:
        return None
    xy, yaw, rect = spot
    target = draw.box("block", size, xy, yaw, rng.uniform(.05, .10))
    reach = max(size[:2])
    # Keep the hand's approach side and the swept path free of distractors.
    corridor = _segment_rect(xy - unit*(reach/2 + .07), xy + unit*(distance + reach/2), reach/2 + .02)
    others = draw.distractors([rect, corridor])
    if others is None:
        return None
    scene = SceneSpec("push_block", objects=_shuffled(rng, [target, *others]))
    instruction = f"Push the {target.label} 5 cm {DIRECTIONS[direction]}."
    goal = dict(kind="push", target=target.id, direction_xy=list(direction), distance_mm=PUSH_DISTANCE_MM)
    return scene, instruction, goal


@_retry
def _place_block(rng):
    draw = _Draw(rng)
    half = rng.uniform(.045, .060, 2)
    zone_yaw = rng.uniform(-math.radians(10), math.radians(10))
    zone_xy = _uniform_xy(rng)
    zone_rect = _Rect(zone_xy[0], zone_xy[1], half[0], half[1], zone_yaw)
    size = draw.block_size()
    spot = draw.place(size, [zone_rect])
    if spot is None:
        return None
    xy, yaw, rect = spot
    target = draw.box("block", size, xy, yaw, rng.uniform(.05, .10))
    zone = draw.zone(zone_xy, half, zone_yaw)
    others = draw.distractors([rect, zone_rect])
    if others is None:
        return None
    scene = SceneSpec("place_block", objects=_shuffled(rng, [target, *others]), regions=(zone,))
    goal = dict(kind="in_region", target=target.id, region=_region_goal(zone))
    return scene, f"Put the {target.label} in the {zone.label}.", goal


def _book_size(rng):
    return (float(rng.uniform(.140, .165)), float(rng.uniform(.100, .115)), float(rng.uniform(.018, .024)))


def _book_and_zone(rng, footprint_size):
    """Centres for a book-sized footprint and a zone that fits it, on opposite sides of the band.

    The band is only 130 mm deep, so the book's long side runs roughly along Y
    (yaw 90 +/- 15 deg); that leaves room along X for the zone and a distractor."""
    side = 1 if rng.random() < .5 else -1
    xy = np.array([side*rng.uniform(.07, .15), rng.uniform(.25, .28)])
    yaw = math.pi/2 + rng.uniform(-math.radians(15), math.radians(15))
    rect = _footprint(xy, footprint_size, yaw)
    margin = rng.uniform(.015, .030, 2)
    half = (footprint_size[1]/2 + margin[0], footprint_size[0]/2 + margin[1])
    for _ in range(100):
        zone_xy = np.array([-side*rng.uniform(0., .16), rng.uniform(.25, .28)])
        zone_rect = _Rect(zone_xy[0], zone_xy[1], half[0], half[1])
        if not _overlap(rect, zone_rect, CLEARANCE_M):
            return xy, yaw, rect, zone_xy, half, zone_rect
    return None


@_retry
def _slide_book(rng):
    draw = _Draw(rng)
    size = _book_size(rng)
    layout = _book_and_zone(rng, size)
    if layout is None:
        return None
    xy, yaw, rect, zone_xy, half, zone_rect = layout
    book = draw.box("book", size, xy, yaw, rng.uniform(.15, .30), friction=(.6, .005, .0001))
    zone = draw.zone(zone_xy, half)
    # The swept path, as wide as the book's extent across it.
    across = abs(math.cos(yaw))*rect.hy + abs(math.sin(yaw))*rect.hx
    corridor = _segment_rect(xy, zone_xy, across + .01)
    others = draw.distractors([rect, zone_rect, corridor])
    if others is None:
        return None
    scene = SceneSpec("slide_book", objects=_shuffled(rng, [book, *others]), regions=(zone,))
    goal = dict(kind="in_region", target=book.id, region=_region_goal(zone))
    return scene, f"Slide the {book.label} across the table into the {zone.label}.", goal


@_retry
def _unstack_book(rng):
    draw = _Draw(rng)
    size = _book_size(rng)
    stack_size = (size[0]*rng.uniform(.85, 1.05), size[1]*rng.uniform(.85, 1.05), rng.uniform(.030, .045))
    footprint = (max(size[0], stack_size[0]), max(size[1], stack_size[1]))
    layout = _book_and_zone(rng, footprint)
    if layout is None:
        return None
    xy, yaw, rect, zone_xy, half, zone_rect = layout
    stack = draw.box("stack", stack_size, xy, yaw, rng.uniform(.40, .70), friction=(.6, .005, .0001))
    book_xy = xy + rng.uniform(-.005, .005, 2)
    book = draw.box("book", size, book_xy, yaw + rng.uniform(-math.radians(5), math.radians(5)),
                    rng.uniform(.15, .30), below=stack, friction=(.6, .005, .0001))
    zone = draw.zone(zone_xy, half)
    others = draw.distractors([rect, zone_rect])
    if others is None:
        return None
    scene = SceneSpec("unstack_book", objects=_shuffled(rng, [book, stack, *others]), regions=(zone,))
    goal = dict(kind="in_region", target=book.id, region=_region_goal(zone), support=stack.id)
    return scene, f"Take the {book.label} off the {stack.label} and put it in the {zone.label}.", goal


# ---------------------------------------------------------------- the suite

_PLACED_STRICT = ("every corner of the {what} inside the zone, resting on the table, stable, released, "
                  "tilt under 10 deg, every other object moved under 10 mm")

TASKS = {task.name: task for task in (
    TaskSpec("touch_block", (1, 2, 3, 6, 7),
             goal_loose="any part of an arm presses the target with over 0.05 N for 3 samples",
             goal_strict="touched, the target ends within 15 mm of where it started, stable, released, "
                         "tilt under 10 deg, every other object moved under 10 mm",
             budget_s=30., sampler=_touch_block),
    TaskSpec("push_block", (1, 2, 3, 4, 6, 7),
             goal_loose="the target moved at least 25 mm along the stated direction and under 25 mm across it",
             goal_strict="the target moved 50 +/- 12 mm along the stated direction and under 12 mm across it, "
                         "stable, released, tilt under 10 deg, every other object moved under 10 mm",
             budget_s=45., sampler=_push_block),
    TaskSpec("place_block", (1, 2, 3, 4, 5, 6, 7),
             goal_loose="the target's centre ends inside the zone",
             goal_strict=_PLACED_STRICT.format(what="block"),
             budget_s=60., sampler=_place_block),
    TaskSpec("slide_book", (1, 2, 3, 4, 6, 7),
             goal_loose="the book's centre ends inside the zone",
             goal_strict=_PLACED_STRICT.format(what="book"),
             # Successful slides take 53-117 s of sim time (several push strokes and re-measures);
             # budgets are about 2-3x a good run, so 60 s cut off runs that were working.
             budget_s=120., sampler=_slide_book),
    TaskSpec("unstack_book", (1, 2, 3, 4, 5, 6, 7),
             goal_loose="the book's centre ends inside the zone",
             goal_strict=_PLACED_STRICT.format(what="book"),
             # No full success to measure yet; it needs at least the slide's pushes plus clearing the stack.
             budget_s=150., sampler=_unstack_book),
)}

SUITES = {"core": tuple(TASKS)}
