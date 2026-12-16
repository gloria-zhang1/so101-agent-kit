"""Tidy-table steps on the station twin: a random table for each step and seed, and a grade from
the twin's true poses.

The run-time model sees only the instruction, the cameras and the bench. The grade compares the
twin's true poses before and after the run; it never reads anything the model produced.

  .venv/bin/python -m eval.real_tasks 3 --seed 7     # print the scene and instruction for step 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motion import real_arm
from perception import tower

ROOT = Path(__file__).resolve().parents[1]
STEPS = json.loads((ROOT / "eval" / "tidy_table.json").read_text())["steps"]

# Generic item kinds. Sizes in mm: box [x, y, z]; cylinder [diameter, length].
KINDS = {
    "block": dict(shape="box", size_mm=[32, 32, 32], mass_g=30),
    "tile": dict(shape="box", size_mm=[70, 42, 16], mass_g=35),
    "cylinder": dict(shape="cylinder", lying=True, size_mm=[22, 75], mass_g=25),
    "big block": dict(shape="box", size_mm=[52, 48, 50], mass_g=45, friction="1.2 .01 .0002"),
    "peg": dict(shape="cylinder", lying=False, size_mm=[30, 60], mass_g=35),
}
COLOURS = {"red": ".80 .15 .15 1", "blue": ".15 .30 .85 1", "green": ".20 .65 .25 1", "yellow": ".90 .80 .15 1",
           "purple": ".55 .25 .70 1", "orange": ".95 .55 .10 1", "black": ".08 .08 .09 1"}
CONTAINERS = {
    "white tray": dict(shape="container", size_mm=[130, 90, 55], wall_mm=3, mass_g=80, rgba=".95 .95 .95 1"),
    "grey bin": dict(shape="container", size_mm=[120, 110, 50], wall_mm=3, mass_g=80, rgba=".55 .57 .60 1"),
}
# Where things may stand (board mm): in front of both arms, inside their comfortable reach.
REGION_X = (-200.0, 280.0)
REGION_Y = (-140.0, 100.0)
COMFORT_MM = (140.0, 300.0)
FAR_MM = (290.0, 335.0)


def _footprint(spec):
    size = spec["size_mm"]
    if spec["shape"] == "cylinder":
        return (size[1] if spec.get("lying", True) else size[0]) / 2
    return float(np.hypot(size[0], size[1])) / 2


def _height(spec):
    size = spec["size_mm"]
    if spec["shape"] == "cylinder":
        return size[0] if spec.get("lying", True) else size[1]
    return size[2]


_FRAMES = {}


def reachable_by(xy, top_mm, above_mm=60.0):
    """Hands that can hover above_mm over a thing whose top is top_mm high at board xy."""
    hands = []
    for hand in ("left", "right"):
        frames = _FRAMES.setdefault(hand, real_arm.Frames(hand))
        base = frames.board_from_base[:3, 3]
        if not COMFORT_MM[0] <= np.hypot(*(np.asarray(xy) - base[:2])) <= FAR_MM[1]:
            continue
        point = tower.above_table(tower.on_table([xy[0], xy[1], 0.0]), top_mm + above_mm)
        try:
            real_arm.solve_reach(frames.to_base_m(point), frames.down, max_tilt_deg=45)
            hands.append(hand)
        except real_arm.Unreachable:
            pass
    return hands


def _base_distance(xy):
    return min(np.hypot(*(np.asarray(xy) - _FRAMES.setdefault(h, real_arm.Frames(h)).board_from_base[:3, 3][:2]))
               for h in ("left", "right"))


class _Table:
    def __init__(self, rng):
        self.rng, self.placed = rng, []

    def put(self, spec, *, near=None, gap=(30.0, 200.0), far=False, against=None, hands=None, tries=400):
        """Place spec at a random free spot, reachable by at least one hand. near=(x, y, radius): within
        gap of that thing. against=a placed container spec: touching the outside of one of its walls."""
        radius = _footprint(spec)
        for _ in range(tries):
            ignore = None
            if against is not None:
                yaw = np.radians(against["yaw_deg"])
                axes = [np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])]
                k = int(self.rng.integers(2))
                half = np.asarray(against["size_mm"][:2], float) / 2
                own = min(spec["size_mm"][:2]) / 2 if spec["shape"] == "box" else spec["size_mm"][0] / 2
                side = self.rng.choice([-1.0, 1.0])
                along = self.rng.uniform(-0.6, 0.6) * half[1 - k]
                xy = np.asarray(against["board_mm"], float) + side * axes[k] * (half[k] + own + 3) + along * axes[1 - k]
                ignore = tuple(against["board_mm"])
            elif near is not None:
                angle = self.rng.uniform(0, 2 * np.pi)
                dist = near[2] + radius + self.rng.uniform(*gap)
                xy = np.array(near[:2]) + dist * np.array([np.cos(angle), np.sin(angle)])
            else:
                xy = np.array([self.rng.uniform(*REGION_X), self.rng.uniform(*REGION_Y)])
            band = FAR_MM if far else (COMFORT_MM[0], FAR_MM[0])
            if not band[0] <= _base_distance(xy) <= band[1]:
                continue
            clear = 8 if (near is not None or against is not None) else 30
            if any(np.hypot(*(xy - p[:2])) < radius + p[2] + clear for p in self.placed
                   if ignore is None or (round(p[0], 1), round(p[1], 1)) != ignore):
                continue
            reach = reachable_by(xy, _height(spec))
            if not reach or (hands and not set(reach) & set(hands)):
                continue
            self.placed.append((round(float(xy[0]), 1), round(float(xy[1]), 1), radius))
            return dict(spec, board_mm=[round(float(xy[0]), 1), round(float(xy[1]), 1)],
                        yaw_deg=round(float(self.rng.uniform(0, 180)), 1), reachable_by=reach)
        raise RuntimeError("No free reachable spot; try another seed.")


def twin_scene(step, seed):
    """A random table for a tidy-table step: (scene dict for the twin, task dict for the trial).

    task = {instruction, targets: {item id: container id}, others: [ids that should stay put]}.
    Steps 1-3 put the item where a hand that reaches the container also reaches it."""
    for attempt in range(50):
        try:
            return _scene(step, seed, np.random.default_rng([int(step), int(seed), attempt]))
        except RuntimeError:
            continue
    raise RuntimeError(f"No table found for step {step}, seed {seed}.")


def _scene(step, seed, rng):
    table = _Table(rng)
    colours = list(COLOURS)
    rng.shuffle(colours)
    names = list(CONTAINERS)
    rng.shuffle(names)
    objects, targets, others = [], {}, []

    def item(kind, colour, **place):
        spec = table.put(dict(KINDS[kind], id=f"item_{len(objects) + 1}", rgba=COLOURS[colour]), **place)
        spec["label"] = f"{colour} {kind}"
        objects.append(spec)
        return spec

    def container(name):
        spec = table.put(dict(CONTAINERS[name], id=name.replace(" ", "_")))
        spec["label"] = name
        objects.append(spec)
        return spec

    box = container(names[0])
    if step in (1, 2, 3, 4):
        kinds = ["block", "cylinder"] if step in (1, 3) else ["tile", "big block", "peg", "cylinder"]
        kind = kinds[int(rng.integers(len(kinds)))]
        if step == 4:
            hard = ("far", "against")[int(rng.integers(2))]
            if hard == "far":
                target = item(kind, colours[0], far=True)
            else:
                target = item(kind, colours[0], against=box)
        else:
            target = item(kind, colours[0], hands=box["reachable_by"] if step < 4 else None)
        targets[target["id"]] = box["id"]
        if step == 3:
            for k in range(int(rng.integers(3, 6))):
                other = item(("block", "tile", "peg", "cylinder")[k % 4], colours[k + 1],
                             near=(*target["board_mm"], _footprint(target)), gap=(8.0, 40.0))
                others.append(other["id"])
        instruction = f"Put the {target['label']} into the {box['label']}."
        if step == 3:
            instruction += " Leave everything else where it is."
    else:
        bin_ = container(names[1])
        kinds = ["block", "cylinder", "tile", "peg", "block"][: int(rng.integers(3, 6))]
        for k, kind in enumerate(kinds):
            spec = item(kind, colours[k])
            # Sorted by a property the pictures show without doubt: square corners or round.
            targets[spec["id"]] = box["id"] if KINDS[kind]["shape"] == "box" else bin_["id"]
        instruction = (f"Tidy the table: put every square-cornered thing (blocks, flat tiles) in the {box['label']} "
                       f"and every round thing (cylinders, pegs) in the {bin_['label']}.")
        others = [bin_["id"]]
    others.append(box["id"])
    scene = dict(note=f"tidy_table step {step}, seed {seed}", objects=objects)
    return scene, dict(step=step, seed=seed, instruction=instruction, targets=targets, others=others)


TIPPED_DEG = 20.0


def grade_twin(task, before, after):
    """Grade a twin trial from true poses: per target, did it move and is it in the right container;
    strict also needs everything else to have stayed put (items 15 mm, containers 20 mm) and upright
    (tilted no more than 20 degrees from how it started). Containers are task["containers"] when the task
    lists them, else ids not starting with item_."""
    items = {}
    for item_id, container_id in task["targets"].items():
        moved = float(np.linalg.norm(np.subtract(after[item_id]["board_mm"], before[item_id]["board_mm"])))
        items[item_id] = dict(moved_mm=round(moved, 1), moved=moved >= 10, inside=after[item_id].get("inside"),
                              placed=after[item_id].get("inside") == container_id)
    disturbed, tipped = {}, {}
    containers = task.get("containers")
    for other in task.get("others", []):
        shift = float(np.linalg.norm(np.subtract(after[other]["board_mm"][:2], before[other]["board_mm"][:2])))
        item = other not in containers if containers is not None else other.startswith("item_")
        if shift > (15.0 if item else 20.0):
            disturbed[other] = round(shift, 1)
        tilt = abs(after[other].get("tilt_deg", 0.0) - before[other].get("tilt_deg", 0.0))
        if tilt > TIPPED_DEG:
            tipped[other] = round(tilt, 1)
            disturbed.setdefault(other, round(shift, 1))
    placed = all(v["placed"] for v in items.values())
    stage = ("placed strict" if placed and not disturbed else "placed" if placed
             else "object moved" if any(v["moved"] for v in items.values()) else "not moved")
    return dict(grader="twin truth", success=placed, strict=placed and not disturbed, stage=stage,
                placed=sum(v["placed"] for v in items.values()), of=len(items), items=items, disturbed=disturbed,
                tipped=tipped)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", type=int, choices=range(1, 6))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    scene, task = twin_scene(args.step, args.seed)
    print(json.dumps(dict(task=task, scene=scene), indent=1))


if __name__ == "__main__":
    main()
