"""The real eval set v1-lite (eval/real_eval_v1.json) rebuilt on the station twin, so run-time models can be
compared on the same five tasks without the arms (the owner, 2026-12-14).

Each task and setup (A, B mirrored between the arms) is the real table, laid out in board millimetres. Each
seed moves every thing by up to 12 mm and turns it by up to 15 degrees. Stand-ins:
- lipstick: a lying cylinder, 24 x 78 mm;
- white box: an open container, 130 x 90 x 55 mm;
- cloth: a low rigid pad, 80 x 70 x 30 mm (the twin has no soft things: this is easier than real cloth);
- pen: a lying cylinder, 10 x 140 mm;
- candle cup: a standing cylinder, 50 x 55 mm;
- snack packet: a flat tile, 90 x 60 x 12 mm;
- bowl: an open container, 120 x 120 x 50 mm.

The grade comes from the twin's true poses (eval.real_tasks.grade_twin): placed means each target is in its
container. Strict also needs the listed others to have stayed put (within 20 mm). What
counts follows the owner's grading of sitting 1:
- t1, t2: the box should stay;
- t3: the box and the clutter should stay;
- t4: moving the box is the intended first move, so nothing is listed;
- t5: the containers should stay.

  .venv/bin/python -m eval.twin_eval t3 B --seed 1      # print the scene and task
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from eval import real_tasks

EVAL_SET_NAME = "twin eval v1-lite"
PLUS_SET_NAME = "twin eval v1-plus"       # the step-ups: the same tasks on harder tables
MIDDLE_X = 40.5                       # halfway between the arms' bases (board mm)

THINGS = {
    "lipstick": dict(shape="cylinder", lying=True, size_mm=[24, 78], mass_g=30, rgba=".08 .08 .09 1"),
    "white_box": dict(shape="container", size_mm=[130, 90, 55], wall_mm=3, mass_g=80, rgba=".95 .95 .95 1"),
    "cloth": dict(shape="box", size_mm=[80, 70, 30], mass_g=25, friction="1.3 .01 .0002", rgba=".75 .55 .65 1"),
    "pen": dict(shape="cylinder", lying=True, size_mm=[10, 140], mass_g=15, rgba=".1 .1 .12 1"),
    "candle_cup": dict(shape="cylinder", lying=False, size_mm=[50, 55], mass_g=60, rgba=".92 .9 .85 1"),
    "snack_packet": dict(shape="box", size_mm=[90, 60, 12], mass_g=20, rgba=".95 .55 .1 1"),
    "bowl": dict(shape="container", size_mm=[120, 120, 50], wall_mm=4, mass_g=150, rgba=".9 .82 .8 1"),
    "block": dict(shape="box", size_mm=[52, 48, 50], mass_g=300, friction="1.2 .01 .0002", rgba=".35 .3 .28 1"),
}

# Setup A, board mm and yaw (degrees): x across (left arm at -102, right arm at 183), y toward the arms.
# Setup B mirrors every x about the middle between the arms.
LAYOUTS = {
    "t1": dict(lipstick=(-55, 20, 90), white_box=(150, -10, 0)),
    "t2": dict(cloth=(-55, 10, 0), white_box=(150, -10, 0)),
    "t3": dict(lipstick=(40, 20, 90), pen=(-25, 35, 80), candle_cup=(100, 30, 0), snack_packet=(40, -50, 10),
               white_box=(175, -60, 0)),
    "t4": dict(white_box=(40, -40, 0), lipstick=(-39, -40, 90)),       # against the wall that faces the left arm
    "t5": dict(lipstick=(10, 40, 90), pen=(80, 45, 70), cloth=(45, -30, 0), white_box=(175, -50, 0),
               bowl=(-90, -50, 0)),
}
TARGETS = {"t1": {"lipstick": "white_box"}, "t2": {"cloth": "white_box"}, "t3": {"lipstick": "white_box"},
           "t4": {"lipstick": "white_box"}, "t5": {"lipstick": "white_box", "pen": "white_box", "cloth": "bowl"}}
OTHERS = {"t1": ["white_box"], "t2": ["white_box"], "t3": ["white_box", "pen", "candle_cup", "snack_packet"],
          "t4": [], "t5": ["white_box", "bowl"]}
STEPS = {"t1": 1, "t2": 2, "t3": 3, "t4": 4, "t5": 5}
AGAINST = {"t4": ("lipstick", "white_box")}       # stays touching the box wall, whatever the jitter

# Step-ups (level 2): the same instructions on tables that need a decision, not a recipe. Each seed shifts the
# whole table together (up to 10 mm), so the designed gaps stay.
#   t1+ only the left arm reaches the lipstick, only the right arm reaches the box: hand over, or push across;
#   t2+ the cloth pad sandwiched between the box wall and a heavy block: no jaw room on two sides;
#   t3+ neighbours 15 mm from the lipstick on three sides (less than the jaw needs): move one, put it back;
#   t4+ the lipstick trapped between the box wall and a heavy block;
#   t5+ things spread so that some must cross to the other arm's container.
PLUS = {
    "t1": dict(lipstick=(-230, 0, 90), white_box=(300, -20, 0)),
    "t2": dict(white_box=(130, -40, 0), cloth=(23, -40, 0), block=(-45, -40, 0)),
    "t3": dict(lipstick=(40, 10, 90), pen=(8, 10, 90), candle_cup=(92, 10, 0), snack_packet=(40, 94, 0),
               white_box=(175, -60, 0)),
    "t4": dict(white_box=(40, -40, 0), lipstick=(-39, -40, 90), block=(-79, -40, 0)),
    "t5": dict(bowl=(-150, -40, 0), white_box=(250, -40, 0), lipstick=(-60, 40, 90), pen=(170, 70, 70),
               candle_cup=(60, 0, 0), cloth=(200, 48, 0)),
}
PLUS_TARGETS = {**TARGETS, "t5": {"lipstick": "white_box", "pen": "white_box", "candle_cup": "white_box", "cloth": "bowl"}}
PLUS_OTHERS = {**OTHERS, "t2": ["white_box", "block"], "t4": ["block"]}


def _instruction(task_id):
    from eval.agent_trial import eval_set
    return next(t["instruction"] for t in eval_set()["tasks"] if t["id"] == task_id)


def scene(task_id, setup, seed, level=1):
    """(scene dict for the twin, task dict for the trial) for one task, setup and seed. level 2: the step-up."""
    if task_id not in LAYOUTS or setup not in ("A", "B") or level not in (1, 2):
        raise ValueError(f"No twin layout for {task_id} {setup} level {level}.")
    rng = np.random.default_rng([int(task_id[1:]), ord(setup), int(seed), int(level)])
    if level == 2:
        return _plus(task_id, setup, seed, rng)
    objects = {}
    for name, (x, y, yaw) in LAYOUTS[task_id].items():
        if setup == "B":
            x, yaw = 2 * MIDDLE_X - x, (180 - yaw) % 180
        dx, dy = rng.uniform(-12, 12, 2)
        objects[name] = dict(THINGS[name], id=name, label=name.replace("_", " "),
                             board_mm=[round(x + dx, 1), round(y + dy, 1)],
                             yaw_deg=round(float(yaw + rng.uniform(-15, 15)), 1))
    if task_id in AGAINST:                                   # keep the lipstick touching the box from outside
        thing, box = AGAINST[task_id]
        side = -1.0 if setup == "A" else 1.0
        bx, by = objects[box]["board_mm"]
        objects[box]["yaw_deg"] = 0.0
        objects[thing]["board_mm"] = [round(bx + side * (THINGS[box]["size_mm"][0] / 2 + THINGS[thing]["size_mm"][0] / 2 + 2), 1),
                                      round(by + rng.uniform(-15, 15), 1)]
        objects[thing]["yaw_deg"] = 90.0
    for spec in objects.values():
        spec["reachable_by"] = real_tasks.reachable_by(spec["board_mm"], real_tasks._height(spec))
    task = dict(instruction=_instruction(task_id), targets=dict(TARGETS[task_id]), others=list(OTHERS[task_id]),
                containers=_containers(objects), eval_task=task_id, setup=setup, seed=int(seed))
    return dict(note=f"{EVAL_SET_NAME} {task_id}{setup} seed {seed}", objects=list(objects.values())), task


def _containers(objects):
    """Ids of the containers on the table: the grader allows these 20 mm of drift, everything else 15 mm."""
    specs = objects.values() if isinstance(objects, dict) else objects
    return [spec["id"] for spec in specs if spec.get("shape") == "container"]


def _plus(task_id, setup, seed, rng):
    shift = rng.uniform(-10, 10, 2)
    objects = []
    for name, (x, y, yaw) in PLUS[task_id].items():
        if setup == "B":
            x, yaw = 2 * MIDDLE_X - x, (180 - yaw) % 180
        spec = dict(THINGS[name], id=name, label=name.replace("_", " "),
                    board_mm=[round(x + shift[0], 1), round(y + shift[1], 1)], yaw_deg=float(yaw))
        spec["reachable_by"] = real_tasks.reachable_by(spec["board_mm"], real_tasks._height(spec))
        objects.append(spec)
    task = dict(instruction=_instruction(task_id), targets=dict(PLUS_TARGETS[task_id]),
                others=list(PLUS_OTHERS[task_id]), containers=_containers(objects), eval_task=task_id, setup=setup,
                seed=int(seed), level=2)
    return dict(note=f"{PLUS_SET_NAME} {task_id}{setup} seed {seed}", objects=objects), task


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=sorted(LAYOUTS))
    p.add_argument("setup", choices=("A", "B"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--level", type=int, default=1, choices=(1, 2))
    args = p.parse_args(argv)
    built, task = scene(args.task, args.setup, args.seed, args.level)
    print(json.dumps(dict(task=task, scene=built), indent=1))


if __name__ == "__main__":
    main()
