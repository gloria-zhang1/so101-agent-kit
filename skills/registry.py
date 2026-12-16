"""The skill menu a planner sees, and the one place skill calls are checked and run.

describe() lists each skill with a strict JSON schema (every property required,
no extras, optional values nullable), its preconditions, postcondition and the
reason codes it can return. run() resolves object and region ids through
perception, calls the skill, and always returns a SkillResult: skill failures
come back as results, while an unknown skill or malformed arguments raise
ValueError (a planner bug, not a robot outcome).
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from harness.contracts import HANDS, failure, validate_skill_result
from skills import manipulation as m


def _nullable(schema):
    return {"anyOf": [schema, {"type": "null"}]}


HAND = {"type": "string", "enum": list(HANDS)}
OBJECT_ID = {"type": "string", "description": "id of a perceived object"}
REGION_ID = {"type": "string", "description": "id of a perceived region"}
XYZ_MM = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
SURFACE = _nullable({"type": "string", "enum": list(m.SURFACES),
                     "description": "fingertips (default) or flat_face: the flat back of the fixed jaw"})


def _params(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


@dataclass(frozen=True)
class SkillSpec:
    name: str
    summary: str
    parameters: dict
    preconditions: str
    postcondition: str
    reasons: tuple
    call: Callable = field(repr=False, compare=False)

    def describe(self):
        return dict(name=self.name, summary=self.summary, parameters=self.parameters,
                    preconditions=self.preconditions, postcondition=self.postcondition,
                    reasons=list(self.reasons))


def _object(ctx, object_id):
    if not isinstance(object_id, str):
        raise ValueError("object_id must be a string.")
    return ctx.perception.track(object_id)


def _region(ctx, region_id):
    for region in ctx.perception.snapshot()["regions"]:
        if region["id"] == region_id:
            return region
    return None


def _missing(kind, ident):
    return failure("unknown_object", f"Perception has no {kind} with id {ident!r} right now.")


def _grasp(ctx, args):
    obj = _object(ctx, args["object_id"])
    if obj is None:
        return _missing("object", args["object_id"])
    return m.grasp(ctx, args["hand"], obj, close_across=args["close_across"])


def _place(ctx, args):
    region = _region(ctx, args["region_id"])
    if region is None:
        return _missing("region", args["region_id"])
    turn = args["turn_deg"]
    return m.place(ctx, args["hand"], region, turn_deg=None if turn is None else float(turn))


def _push(ctx, args):
    obj = _object(ctx, args["object_id"])
    if obj is None:
        return _missing("object", args["object_id"])
    return m.push(ctx, args["hand"], obj, float(args["direction_deg"]), float(args["distance_mm"]),
                  surface=args["surface"] or "fingertips")


def _xyz(value):
    if (not isinstance(value, list) or len(value) != 3
            or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in value)):
        raise ValueError("Positions are three finite numbers in millimetres.")
    return [float(v) for v in value]


def _move(ctx, args):
    from motion.servo import move_to
    from skills.manipulation import surroundings
    return move_to(ctx.sim, args["hand"], np.asarray(_xyz(args["xyz_mm"])) / 1000,
                   grip="close" if args["hand"] in ctx.holding else "hold", mux=ctx.mux, stop_check=ctx.stop_check,
                   **surroundings(ctx, args["hand"]))


SKILLS = (
    SkillSpec("grasp", "Close one hand around an object from above and lift it 20 mm to confirm the hold. "
                       "The wrist rolls so the jaw closes across the chosen side.",
              _params(hand=HAND, object_id=OBJECT_ID,
                      close_across=_nullable({"type": "string", "enum": list(m.CLOSE_ACROSS),
                                              "description": "which horizontal side the jaw closes across; "
                                                             "null picks whichever fits and reaches"})),
              "The hand is empty; the chosen side of the object is at most about 60 mm across (the fingers swing "
              "sideways past about 80 mm of opening, and the grasp needs 20 mm to spare); a grasp pose is reachable.",
              "The object rose with the hand and both jaws touch it.",
              ("precondition_failed", "jaw_range", "unreachable", "blocked", "missed", "no_contact", "slipped",
               "not_lifted", "unknown_object", "timeout", "interrupted"), _grasp),
    SkillSpec("lift_test", "Raise the holding hand 20 mm and check the object rises with it.",
              _params(hand=HAND),
              "The hand holds an object.",
              "The object rose at least 70% of the lift without shifting in the hand.",
              ("precondition_failed", "slipped", "not_lifted", "unknown_object"),
              lambda ctx, a: m.lift_test(ctx, a["hand"])),
    SkillSpec("place", "Lower the held object onto the table inside a region, open the jaw and withdraw. "
                       "Optionally turn it about the vertical first with a wrist roll.",
              _params(hand=HAND, region_id=REGION_ID,
                      turn_deg=_nullable({"type": "number", "minimum": -180, "maximum": 180,
                                          "description": "turn the held object this much before placing; "
                                                         "null leaves the heading free"})),
              "The hand holds an object; a lowering pose over the region is reachable; a turn needs an object "
              "grasped from straight above and a wrist roll within range (a box turned 180 degrees looks the same).",
              "The object rests flat on the table with its centre in the region, the jaw is clear, and a requested "
              "turn landed within 15 degrees.",
              ("precondition_failed", "unreachable", "blocked", "missed", "not_released", "unknown_object",
               "timeout", "interrupted"), _place),
    SkillSpec("push", "Slide an object along the table with the closed fingertips or the flat back of the "
                      "fixed jaw. The flat face is a steadier paddle for sideways pushes; it cannot face "
                      "straight away from the robot because the wrist roll range stops short.",
              _params(hand=HAND, object_id=OBJECT_ID,
                      direction_deg={"type": "number", "description": "0 = +X (right), 90 = +Y (away from the tower)"},
                      distance_mm={"type": "number", "minimum": 5, "maximum": 120}, surface=SURFACE),
              "The hand is empty; both ends of the push are reachable with that surface; the flat face needs "
              "an object at least 12 mm tall.",
              "The object moved at least 70% of the distance along the direction, at most 30% sideways.",
              ("precondition_failed", "unreachable", "blocked", "object_not_moved", "slipped", "unknown_object",
               "timeout", "interrupted"), _push),
    SkillSpec("brace", "Bring the closed hand down onto a surface and keep pressing gently, e.g. to steady a "
                       "stack while the other hand works. The flat face presses like a palm, tilted so the "
                       "fingertip end lands first.",
              _params(hand=HAND, xyz_mm=XYZ_MM, surface=SURFACE),
              "The hand is empty; the point is reachable with that surface.",
              "The hand stalled against a surface within 15 mm of the point and keeps pressing.",
              ("precondition_failed", "unreachable", "blocked", "no_contact", "timeout", "interrupted"),
              lambda ctx, a: m.brace(ctx, a["hand"], _xyz(a["xyz_mm"]), surface=a["surface"] or "fingertips")),
    SkillSpec("turn_wrist", "Roll one wrist in place, e.g. to turn a held object or to aim the wrist camera "
                            "(its image rotates with the hand).",
              _params(hand=HAND, degrees={"type": "number", "minimum": -150, "maximum": 150}),
              "The turn stays inside the wrist's roll range (about -157 to +163 degrees).",
              "The measured wrist roll changed by the requested amount within 3 degrees.",
              ("precondition_failed", "blocked"), lambda ctx, a: m.turn_wrist(ctx, a["hand"], float(a["degrees"]))),
    SkillSpec("release", "Open the jaw, withdraw upward and stop holding.",
              _params(hand=HAND), "None.", "Neither jaw touches anything.",
              ("not_released",), lambda ctx, a: m.release(ctx, a["hand"])),
    SkillSpec("retreat", "Raise the hand 50 mm straight up.",
              _params(hand=HAND), "None.", "The hand rose 50 mm.",
              ("unreachable", "blocked", "timeout", "interrupted"), lambda ctx, a: m.retreat(ctx, a["hand"])),
    SkillSpec("stow", "Fold one hand back and up beside its own base, out of the middle of the table.",
              _params(hand=HAND), "None.", "The hand is folded beside its base.",
              ("unreachable", "blocked", "timeout", "interrupted"), lambda ctx, a: m.stow(ctx, a["hand"])),
    SkillSpec("move_to", "Move the hand's tool point to a position (mm, station frame) without touching anything.",
              _params(hand=HAND, xyz_mm=XYZ_MM),
              "The position is reachable.", "The tool point is within 3 mm of the position.",
              ("unreachable", "blocked", "timeout", "interrupted"), _move),
)


def _is_nullable(schema):
    return any(option.get("type") == "null" for option in schema.get("anyOf", ()))


class Registry:
    def __init__(self, skills=SKILLS):
        self._skills = {spec.name: spec for spec in skills}

    def names(self):
        return list(self._skills)

    def describe(self):
        return [spec.describe() for spec in self._skills.values()]

    def run(self, ctx, name, args):
        spec = self._skills.get(name)
        if spec is None:
            raise ValueError(f"Unknown skill {name!r}.")
        properties = spec.parameters["properties"]
        if not isinstance(args, dict):
            raise ValueError(f"{name} takes {sorted(properties)}.")
        # Optional (nullable) arguments may be left out by Python callers; the model always sends them.
        args = {**{key: None for key, schema in properties.items() if _is_nullable(schema)}, **args}
        if set(args) != set(properties):
            raise ValueError(f"{name} takes exactly {sorted(properties)}.")
        if "hand" in args and args["hand"] not in HANDS:
            raise ValueError(f"Unknown hand {args['hand']!r}.")
        return validate_skill_result(spec.call(ctx, args))


REGISTRY = Registry()
