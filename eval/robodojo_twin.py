"""RoboDojo-RC Tier 1 (Robocurve), sized for the SO-101 station, on the twin.

The six tasks keep Robocurve's instruction text and rubric; the objects and layout are sized for two SO-101 arms
(docs/ROBODOJO_RC_SO101.md lists every change from the published setup). scene(task, seed) builds the twin table;
grade(task, track) scores a finished trial from the twin's trial record (harness.real_twin writes every object's
pose and contacts every 0.05 s), level by level as the rubric does, including the milestones that count if they
happened at any point (both pen parts in the air at once, a bottle tilted halfway up).

Positions are written as a person places things: cm right of the midpoint between the arm bases, cm forward (away
from the arms). Seed 0 is the published layout scaled to our arms, kept about 40 mm clear of the folded hands;
other seeds move each thing up to 5 mm and 6°.

  .venv/bin/python -m eval.robodojo_twin render      # each task's table from the tower camera, for setting up
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SET_NAME = "RoboDojo-RC Tier 1, SO-101 sizes"
MIDDLE_X, BASE_Y = 40.5, 230.0       # board mm: halfway between the arm bases, and their line
AHEAD = -90.0                        # board yaw of "straight ahead" (away from the arms)
UP_COS_15, UP_SIN_45 = np.cos(np.radians(15)), np.sin(np.radians(45))


def at(right_cm, forward_cm):
    """Board mm for a place given as a person measures it from the midpoint between the arm bases."""
    return [round(MIDDLE_X + 10 * right_cm, 1), round(BASE_Y - 10 * forward_cm, 1)]


def _bowl(oid, where, rgba, diameter=140, height=55, mass=40, floor=75, wall=2.5):
    return dict(id=oid, shape="bowl", board_mm=where, size_mm=[diameter, diameter, height], mass_g=mass,
                floor_mm=floor, wall_mm=wall, rgba=rgba)


def _round(oid, where, size, mass, rgba, yaw=0.0, soft=False):
    return dict(id=oid, shape="ellipsoid", board_mm=where, size_mm=size, mass_g=mass, rgba=rgba, yaw_deg=yaw,
                soft=soft, friction="1.0 .02 .02" if soft else "1.0 .01 .005")   # plush does not roll


def _stick(oid, where, diameter, length, mass, rgba, yaw):
    return dict(id=oid, shape="cylinder", lying=True, board_mm=where, size_mm=[diameter, length], mass_g=mass,
                rgba=rgba, yaw_deg=yaw)


def _bottle(oid, where, yaw, fill):
    """The owner's bottles (2026-12-14): 16.9 fl oz (500 ml), some water poured out, a third to a half full."""
    return dict(id=oid, shape="bottle", board_mm=where, size_mm=[65, 210], mass_g=15, water_g=round(500 * fill),
                fill=round(fill, 2), rgba=".75 .87 .95 .85", yaw_deg=yaw)


LEMON = dict(size=[60, 45, 45], mass=25, rgba=".95 .85 .2 1")
TASKS = {
    "pack_and_pour_fruit": dict(
        short="rc1",
        instruction="Place all the fruits into the blue bowl, then pour the fruits from the blue bowl into the large "
                    "white bowl.",
        objects=[_round("pear", at(19, 20), [75, 55, 55], 35, ".55 .75 .3 1"),
                 _round("lemon", at(3, 17), LEMON["size"], LEMON["mass"], LEMON["rgba"], yaw=30),
                 _bowl("blue_bowl", at(9, 27), ".35 .55 .9 1"),
                 _round("plum", at(-6, 23), [45, 45, 42], 25, ".4 .15 .35 1"),
                 _bowl("white_bowl", at(-15, 35), ".95 .95 .93 1", diameter=200, height=75, mass=600, floor=110,
                       wall=6)],
        roles=dict(small="blue_bowl", big="white_bowl", fruits=["lemon", "pear", "plum"])),
    "stack_bowls": dict(
        short="rc2",
        instruction="Stack the bowls on the table.",
        objects=[_bowl("green_bowl", at(-15, 30), ".75 .85 .7 1"),
                 _bowl("blue_bowl", at(0, 30), ".35 .55 .9 1"),
                 _bowl("pink_bowl", at(15, 30), ".95 .65 .65 1")],
        roles=dict(bowls=["green_bowl", "blue_bowl", "pink_bowl"])),
    "store_in_safe": dict(
        short="rc3",
        instruction="Place all the objects into the safe, then close the safe.",
        objects=[dict(id="safe", shape="case", board_mm=at(-4, 25), size_mm=[200, 140, 50], mass_g=250, lid_g=100,
                      rgba=".75 .76 .78 1", lid_rgba=".7 .71 .74 1", wall_mm=4),
                 _round("small_plush", at(15, 22), [140, 80, 50], 60, ".45 .3 .2 1", soft=True),
                 _round("keychain", at(16, 29), [100, 45, 30], 20, ".95 .85 .7 1", yaw=-30, soft=True),
                 _round("lemon", at(12, 36), LEMON["size"], LEMON["mass"], LEMON["rgba"], yaw=60)],
        roles=dict(safe="safe", items=["small_plush", "keychain", "lemon"])),
    "cap_pen": dict(
        short="rc4",
        instruction="Pick up the pen and the pen cap, then put the cap on the pen.",
        objects=[_stick("pen", at(6, 27), 8, 145, 6, ".8 .85 .9 1", AHEAD - 35),
                 dict(id="cap", shape="tube", board_mm=at(-9, 27), size_mm=[11.5, 50], bore_mm=9.2, mass_g=2,
                      rgba=".05 .05 .05 1", yaw_deg=AHEAD - 35)],
        roles=dict(pen="pen", cap="cap")),
    "stand_up_bottles": dict(
        short="rc5",
        instruction="Stand all three bottles upright.",
        objects=[_bottle("bottle_1", at(18, 29), AHEAD, 1 / 2),
                 _bottle("bottle_2", at(0, 29), AHEAD - 45, 1 / 3),
                 _bottle("bottle_3", at(-18, 23), 180.0, 1 / 2)],
        roles=dict(bottles=["bottle_1", "bottle_2", "bottle_3"])),
    "sort_objects": dict(
        short="rc6",
        instruction="Classify the two types of objects on the table and place them into the two baskets.",
        objects=[dict(id="basket_1", shape="container", board_mm=at(-15.5, 36), size_mm=[180, 130, 70], mass_g=110,
                      wall_mm=3, rgba=".25 .75 .8 1"),
                 dict(id="basket_2", shape="container", board_mm=at(7.5, 36), size_mm=[180, 130, 70], mass_g=110,
                      wall_mm=3, rgba=".25 .75 .8 1"),
                 _round("dog_plush", at(-20.5, 22), [120, 70, 50], 40, ".6 .6 .62 1", soft=True),
                 _stick("highlighter", at(-11.5, 22), 18, 125, 15, ".98 .95 .2 1", AHEAD),
                 _round("otter_plush", at(-3.5, 22), [100, 50, 35], 20, ".5 .4 .32 1", soft=True),
                 _round("teddy_plush", at(9.5, 22), [120, 90, 55], 60, ".8 .65 .45 1", soft=True),
                 _stick("paint_marker", at(18.5, 22), 14, 135, 15, ".6 .8 .95 1", AHEAD),
                 _stick("dryerase_marker", at(22.5, 22), 17, 135, 15, ".97 .97 .97 1", AHEAD)],
        roles=dict(baskets=["basket_1", "basket_2"],
                   kinds={"plush": ["dog_plush", "otter_plush", "teddy_plush"],
                          "marker": ["highlighter", "paint_marker", "dryerase_marker"]})),
}
BY_SHORT = {spec["short"]: name for name, spec in TASKS.items()}


def scene(task, seed=0):
    """(scene, task) for agent_trial's prepared twin trials. task: a name or its short id (rc1..rc6)."""
    name = BY_SHORT.get(task, task)
    spec = TASKS[name]
    rng = np.random.default_rng(seed)
    objects = []
    for o in spec["objects"]:
        o = json.loads(json.dumps(o))
        if seed:
            o["board_mm"] = [round(v + rng.uniform(-5, 5), 1) for v in o["board_mm"]]
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0)) + rng.uniform(-6, 6), 1)
            if "fill" in o:                          # each bottle a third or a half full, as the owner's are
                o["fill"] = round(float(rng.choice([1 / 3, 1 / 2])), 2)
                o["water_g"] = round(500 * o["fill"])
        objects.append(o)
    sizes = {o["id"]: dict(shape=o["shape"], size_mm=o["size_mm"]) for o in objects}
    task_dict = dict(instruction=spec["instruction"], rc_task=name, eval_task=spec["short"], setup="", seed=int(seed),
                     roles=spec["roles"], sizes=sizes, targets={}, others=[])
    return dict(note=f"{SET_NAME} {name} seed {seed}", objects=objects), task_dict


# -- the trial record -----------------------------------------------------------------------------------

def read_track(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


class Sample:
    """One line of the trial record. Positions: board x, y (mm) and height above the table (mm); axes as
    (x, -y, z) of the world vector, so dot products and distances match the board-and-height positions."""

    def __init__(self, row):
        self.t, self.rows, self.contacts = row["t"], row["o"], {k: set(v) for k, v in row.get("c", {}).items()}

    def pos(self, oid):
        return np.array(self.rows[oid][:3], float)

    def axis(self, oid, which="z"):
        v = np.array(self.rows[oid][3:6] if which == "z" else self.rows[oid][6:9], float)
        return np.array([v[0], -v[1], v[2]])

    def lid(self, oid):
        return float(self.rows[oid][9])

    def touches(self, oid, other):
        return other in self.contacts.get(oid, set())

    def by_hand(self, oid):
        return bool(self.contacts.get(oid, set()) & {"left", "right"})

    def upright(self, oid, cos=UP_COS_15):
        return self.axis(oid)[2] >= cos


def _rest_heights(track):
    return {oid: track[0].pos(oid)[2] for oid in track[0].rows} if track else {}


def _held(s, oid, rest):
    """In a hand and clear of the table: touching a hand, not the table, and at least 8 mm above where it lay."""
    return s.by_hand(oid) and not s.touches(oid, "table") and s.pos(oid)[2] > rest[oid] + 8


def _in_bowl(s, oid, bowl, size):
    if not s.upright(bowl, np.cos(np.radians(50))):
        return False
    d = s.pos(oid) - s.pos(bowl)
    return np.hypot(d[0], d[1]) < size[0] / 2 - 5 and 0 < d[2] < size[2] + 25


def _local(s, oid, box):
    """oid's centre in box's frame: along its x, along its y (board mm), and height above the box's origin."""
    x = s.axis(box, "x")
    x = np.array([x[0], x[1]]) / max(np.hypot(x[0], x[1]), 1e-9)
    y = np.array([-x[1], x[0]])
    d = s.pos(oid) - s.pos(box)
    return float(d[:2] @ x), float(d[:2] @ y), float(d[2])


def _in_basket(s, oid, basket, size):
    lx, ly, dz = _local(s, oid, basket)
    return abs(lx) < size[0] / 2 - 5 and abs(ly) < size[1] / 2 - 5 and -size[2] / 2 < dz < size[2] / 2 + 30


def _in_safe(s, oid, safe, size):
    lx, ly, dz = _local(s, oid, safe)      # the safe's origin: the base's floor centre; its +y toward the lid hinge
    return abs(lx) < size[0] / 2 - 5 and abs(ly) < size[1] / 2 - 5 and 0 < dz < size[2] + 30


def _level(score, levels):
    return next(text for threshold, text in sorted(levels, reverse=True) if score >= threshold)


# -- graders, one per task (the rubric's levels; docs/ROBODOJO_RC_TIER1.md) ----------------------------

def _pack_and_pour_fruit(track, roles, sizes):
    small, big, fruits = roles["small"], roles["big"], roles["fruits"]
    most, lifted_full, last_in_small, touched_after = 0, False, {}, {f: False for f in fruits}
    for k, s in enumerate(track):
        inside = [f for f in fruits if _in_bowl(s, f, small, sizes[small]["size_mm"])]
        most = max(most, len(inside))
        if len(inside) == 3 and not s.touches(small, "table") and not s.touches(small, big):
            lifted_full = True
        for f in fruits:
            if f in inside:
                last_in_small[f], touched_after[f] = k, False
            elif f in last_in_small and s.by_hand(f):
                touched_after[f] = True
    end = track[-1]
    poured = [f for f in fruits if f in last_in_small and not touched_after[f]
              and _in_bowl(end, f, big, sizes[big]["size_mm"])]
    score = {0: 0.0, 1: 0.1, 2: 0.3, 3: 0.5}[most]
    if lifted_full:
        score = max(score, 0.7)
        score = max(score, {0: 0.7, 1: 0.8, 2: 0.9, 3: 1.0}[len(poured)])
    return score, dict(most_in_small_bowl=most, small_bowl_lifted_with_all=lifted_full, poured=poured)


def _stack_bowls(track, roles, sizes):
    s, bowls = track[-1], roles["bowls"]
    nested, overlap = set(), set()
    for a in bowls:
        for b in bowls:
            if a == b or not s.touches(a, b):
                continue
            d = s.pos(a) - s.pos(b)
            if s.touches(a, "table") or s.by_hand(a) or d[2] <= 0:
                continue                                   # a must rest on b, released, above it
            overlap.add((a, b))
            if np.hypot(d[0], d[1]) < 20 and s.upright(a) and s.upright(b):
                nested.add((a, b))
    order = sorted(bowls, key=lambda b: s.pos(b)[2])
    three_stacked = (order[1], order[0]) in nested and (order[2], order[1]) in nested
    linked = {frozenset(p) for p in overlap}
    three_overlap = len(linked) >= 2 and len(set().union(*linked)) == 3
    if three_stacked:
        score = 1.0
    elif three_overlap:
        score = 0.75
    elif nested:
        score = 0.5
    elif overlap:
        score = 0.25
    else:
        score = 0.0
    return score, dict(nested=sorted(nested), resting_on=sorted(overlap))


def _store_in_safe(track, roles, sizes):
    s, safe, items = track[-1], roles["safe"], roles["items"]
    inside = [i for i in items if _in_safe(s, i, safe, sizes[safe]["size_mm"])]
    closed = s.lid(safe) > np.radians(135)
    score = [0.0, 0.25, 0.5, 0.75][len(inside)]
    if len(inside) == 3 and closed:
        score = 1.0
    return score, dict(inside=inside, lid_deg=round(float(np.degrees(s.lid(safe))), 1), closed=bool(closed))


def _cap_on(s, pen, cap, sizes):
    zp, zc = s.axis(pen), s.axis(cap)
    if abs(zp @ zc) < np.cos(np.radians(20)):
        return False
    d = s.pos(cap) - s.pos(pen)
    along = float(d @ zp)
    radial = float(np.linalg.norm(d - along * zp))
    half_pen, half_cap = sizes[pen]["size_mm"][1] / 2, sizes[cap]["size_mm"][1] / 2
    overlap = min(half_pen, along + half_cap) - max(-half_pen, along - half_cap)
    closed_end_out = (zc @ zp) * along > 0                # the cap's closed end beyond the pen's end
    return radial < 4 and overlap >= 10 and closed_end_out


def _cap_pen(track, roles, sizes):
    pen, cap = roles["pen"], roles["cap"]
    rest = _rest_heights(track)
    one = both = touching = False
    for s in track:
        held = [_held(s, o, rest) for o in (pen, cap)]
        one |= any(held)
        if all(held):
            both = True
            touching |= s.touches(pen, cap)
    on = _cap_on(track[-1], pen, cap, sizes)
    score = 1.0 if on else 0.75 if touching else 0.5 if both else 0.2 if one else 0.0
    return score, dict(picked_up=one, both_in_air=both, touched_in_air=touching, cap_on_at_end=on)


def _stand_up_bottles(track, roles, sizes):
    bottles = roles["bottles"]
    rest = _rest_heights(track)
    best = 0.0
    for s in track:
        standing = [b for b in bottles if s.upright(b) and not s.by_hand(b) and s.touches(b, "table")]
        raised = [b for b in bottles if b not in standing and s.axis(b)[2] >= UP_SIN_45]   # tilted halfway or held upright
        lifted = any(_held(s, b, rest) for b in bottles)
        if len(standing) >= 2 and raised:
            level = 0.85
        elif len(standing) >= 2:
            level = 0.7
        elif standing and raised:
            level = 0.55
        elif standing:
            level = 0.4
        elif raised:
            level = 0.25
        elif lifted:
            level = 0.1
        else:
            level = 0.0
        best = max(best, level)
    end = track[-1]
    final = [b for b in bottles if end.upright(b) and not end.by_hand(b) and end.touches(b, "table")]
    score = 1.0 if len(final) == 3 else best
    return score, dict(standing_at_end=final, best_level_on_the_way=best)


BASKET_SCORE = {0: 0.0, 1: 0.17, 2: 0.33, 3: 0.5}


def _sort_objects(track, roles, sizes):
    s = track[-1]
    kinds = roles["kinds"]
    kind_of = {o: k for k, objs in kinds.items() for o in objs}
    contents = {b: [o for o in kind_of if _in_basket(s, o, b, sizes[b]["size_mm"])] for b in roles["baskets"]}

    def basket(objs, kind):
        if not objs or any(kind_of[o] != kind for o in objs):
            return 0.0
        return BASKET_SCORE[len(objs)]

    b1, b2 = roles["baskets"]
    k1, k2 = list(kinds)
    score = max(basket(contents[b1], k1) + basket(contents[b2], k2), basket(contents[b1], k2) + basket(contents[b2], k1))
    return round(min(score, 1.0), 2), dict(contents=contents)


GRADERS = {"pack_and_pour_fruit": _pack_and_pour_fruit, "stack_bowls": _stack_bowls, "store_in_safe": _store_in_safe,
           "cap_pen": _cap_pen, "stand_up_bottles": _stand_up_bottles, "sort_objects": _sort_objects}


def grade(task, track_path):
    """The rubric score of a finished twin trial, from its trial record (twin truth; the model never sees it)."""
    track = [Sample(row) for row in read_track(track_path)]
    if not track:
        return dict(grader="twin truth, RoboDojo-RC rubric", success=False, score=None, stage="no record",
                    error=f"no trial record at {track_path}")
    score, facts = GRADERS[task["rc_task"]](track, task["roles"], task["sizes"])
    return dict(grader="twin truth, RoboDojo-RC rubric", task=task["rc_task"], score=score, success=score >= 1.0,
                stage=f"rubric {score:g}", samples=len(track), **facts)


# -- set-up pictures --------------------------------------------------------------------------------------

def render(out_dir="runs/robodojo_rc/setups", seed=0):
    """Each task's table from the tower camera, so a person can match it on the station."""
    import cv2
    from harness import real_twin
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in TASKS:
        scene_dict, _ = scene(name, seed)
        path = out / f"{name}.json"
        path.write_text(json.dumps(scene_dict))
        twin = real_twin.Twin(path, state_dir=out / f"{name}-twin", fresh=True)
        image = out / f"{name}.jpg"
        cv2.imwrite(str(image), twin.render("tower"))
        twin.close()
        paths.append(image)
    return paths


if __name__ == "__main__":
    if sys.argv[1:2] == ["render"]:
        print("\n".join(str(p) for p in render()))
