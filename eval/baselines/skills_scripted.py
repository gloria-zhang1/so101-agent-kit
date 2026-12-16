"""A model-free scripted baseline that acts only through the hand skills.

It reads the task the same way velocity_scripted does (object and zone labels,
the verb), but every motion is a skill: brace to touch, push, grasp and place,
or slide with pushes when an object is too wide to grasp. It starts with the
hand nearer the target and tries the other hand when a skill reports
`unreachable`, `jaw_range` or `blocked`.

It never reads the simulator. Skills see the arms through ProprioSim (joint
readings only) and objects through the noisy perception. Comparing it with
velocity_scripted shows what the skill layer adds before any model is involved.
"""

import math
import re

import numpy as np

from eval.baselines.velocity_scripted import BASE_XY, _named
from harness.contracts import HANDS, reason_code
from harness.proprio import ProprioSim
from skills import manipulation as m
from skills.context import SkillContext


RETRY_WITH_OTHER_HAND = ("unreachable", "jaw_range", "blocked")
DIRECTION_WORDS = {"+X": 0., "-X": 180., "+Y": 90., "-Y": -90.}


def _hands_for(x_mm, *also_mm):
    """Hands in order of preference: the one whose base is nearest the farthest of the points."""
    points = [np.array([x_mm, 0.])] if not also_mm else [np.asarray(p[:2], float) for p in also_mm]
    if not also_mm:
        first = HANDS[1] if x_mm >= 0 else HANDS[0]
    else:
        first = min(HANDS, key=lambda h: max(np.linalg.norm(p / 1000 - BASE_XY[h]) for p in points))
    return [first, next(h for h in HANDS if h != first)]


def _other(hand):
    return next(h for h in HANDS if h != hand)


def _try_hands(hands, call):
    """Run call(hand) with each hand in turn until one succeeds or fails for another reason."""
    hand = result = None
    for hand in hands:
        result = call(hand)
        if result["ok"] or reason_code(result) not in RETRY_WITH_OTHER_HAND:
            break
    return hand, result


def _surface_for(direction_deg, height_mm):
    """Flat face sideways and toward the robot; fingertips away from the robot, where the
    wrist roll range stops the flat face short of facing."""
    away = math.sin(math.radians(direction_deg)) > .7
    return "fingertips" if away or height_mm < 12 else "flat_face"


def _push(ctx, hand, seen, direction, mm):
    """Push with the preferred surface; when the push refuses it as too thin, use the fingertips."""
    surface = _surface_for(direction, seen["size_mm"][2])
    result = m.push(ctx, hand, seen, direction, mm, surface=surface)
    if surface == "flat_face" and reason_code(result) == "precondition_failed":
        result = m.push(ctx, hand, seen, direction, mm, surface="fingertips")
    return result


def _slide_to(ctx, target_id, to_xy_mm, rounds=5, close_mm=12., stroke_mm=60.):
    """Push the object toward a point in up to `rounds` strokes of at most `stroke_mm`,
    re-measuring before each. Short strokes keep the arm out of weak, stretched poses."""
    for _ in range(rounds):
        seen = m.measure(ctx, target_id)
        if seen is None:
            return
        delta = np.asarray(to_xy_mm, float) - np.asarray(seen["center_mm"][:2])
        distance = float(np.linalg.norm(delta))
        if distance < close_mm:
            return
        direction = math.degrees(math.atan2(delta[1], delta[0]))
        _try_hands(_hands_for(seen["center_mm"][0]),
                   lambda hand: _push(ctx, hand, seen, direction, min(stroke_mm, max(5., distance))))


def run(env):
    sim = ProprioSim(env.station)
    ctx = SkillContext(sim, env.perception)
    snapshot = env.perception.snapshot()
    instruction = env.instruction
    objects = _named(instruction, snapshot["objects"])
    zones = _named(instruction, snapshot["regions"])
    if not objects:
        return
    target = objects[0]
    env.declare_target(target["id"])
    hands = _hands_for(target["center_mm"][0])
    verb = instruction.split()[0].lower()
    if verb == "touch":
        top = [*target["center_mm"][:2], target["center_mm"][2] + target["size_mm"][2] / 2]
        hand, result = _try_hands(hands, lambda h: m.brace(ctx, h, top))
        if result["ok"]:
            ctx.mux.hold(hand)       # stop pressing, then lift away
            m.retreat(ctx, hand)
    elif verb == "push":
        direction = math.radians(DIRECTION_WORDS[re.search(r"\(([+-][XY])\)", instruction).group(1)])
        distance_mm = 10 * float(re.search(r"(\d+(?:\.\d+)?) cm", instruction).group(1))
        start = m.measure(ctx, target["id"]) or target
        goal = np.asarray(start["center_mm"][:2]) + distance_mm * np.array([math.cos(direction), math.sin(direction)])
        # Re-measure and correct over up to three strokes, as the velocity script does.
        # Corrections finer than the task's own +/-12 mm tolerance do more harm than good.
        _slide_to(ctx, target["id"], goal, rounds=3, close_mm=12., stroke_mm=60.)
    elif zones and verb == "slide":
        _slide_to(ctx, target["id"], zones[0]["center_mm"][:2])
    elif zones:
        # Choose the hand that reaches both the object and the zone, and fold the other
        # hand out of the middle before carrying anything across the table.
        hands = _hands_for(0., target["center_mm"], zones[0]["center_mm"])

        def pick(hand):
            m.stow(ctx, _other(hand))
            return m.grasp(ctx, hand, target)

        hand, result = _try_hands(hands, pick)
        if result["ok"]:
            placed = m.place(ctx, hand, zones[0])
            if reason_code(placed) == "unreachable":
                # No one hand reaches both ends: set it down in the middle and hand over.
                middle = dict(id="handover", label="the middle of the table", center_mm=[0., 250., 0.],
                              half_size_mm=[40., 40.], yaw_deg=0.)
                if m.place(ctx, hand, middle)["ok"]:
                    m.stow(ctx, hand)
                    other = _other(hand)
                    if m.grasp(ctx, other, m.measure(ctx, target["id"]) or target)["ok"]:
                        m.place(ctx, other, zones[0])
        else:
            # Too wide to grasp or it slipped: slide it into the zone instead.
            _slide_to(ctx, target["id"], zones[0]["center_mm"][:2])
