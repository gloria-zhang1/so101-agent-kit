"""Shared shapes for perception, skills, the self-model and evaluation.

Every layer package exchanges these plain dicts. They are JSON-ready so the
run-time model sees exactly what the harness uses.

Conventions (AGENTS.md):
- Hands are named by HANDS and passed as a `hand` parameter.
- The "station" frame is the MuJoCo world: +X right, +Y away from the tower,
  +Z up. Bases sit near x = +/-105 mm; the table top is at z = -10 mm.
- The run-time model sees millimetres and degrees. Code works in metres and
  radians internally and converts at this boundary.
- Timeouts use simulated time (diagnostics()["sim_time_s"]), never wall clock.
- The legacy physical "board" frame never appears in skill arguments.
"""

from typing import Any, TypedDict

from sim_assets.mujoco_station import SIDES


HANDS = tuple(SIDES)
FRAME = "station"

REASON_CODES = (
    "unreachable",          # no joint configuration reaches the requested pose
    "jaw_range",            # the object is wider than the jaw can open
    "precondition_failed",  # a stated precondition did not hold before moving
    "missed",               # the jaw closed without finding the object
    "no_contact",           # the hand never touched what it was meant to touch
    "slipped",              # contact was made but the object did not stay with the hand
    "hold_unconfirmed",     # the jaw stopped just above its empty close: something squashed flat, or nothing
    "landed_on_top",        # the descent stopped on the thing or a neighbour, not beside it
    "not_lifted",           # the object did not rise with the hand
    "blocked",              # motion stalled against something
    "timeout",              # the simulated-time budget ran out
    "object_not_moved",     # the object did not move as requested
    "not_released",         # the object still touches the hand after release
    "interrupted",          # an operator update or stop check ended the skill
    "unknown_object",       # perception has no such object
)

VERDICTS = ("doable", "two_hands", "needs_first_move", "not_doable")


class ObjectState(TypedDict):
    id: str
    label: str
    kind: str
    frame: str
    center_mm: list[float]
    yaw_deg: float
    tilt_deg: float
    size_mm: list[float]
    resting_on: str | None
    uncertainty_mm: float
    stamp_s: float
    source: str


class Region(TypedDict):
    id: str
    label: str
    center_mm: list[float]
    half_size_mm: list[float]
    yaw_deg: float


class SkillResult(TypedDict):
    ok: bool
    reason: str | None
    measurements: dict[str, Any]


def check_hand(hand):
    if hand not in HANDS:
        raise ValueError(f"Unknown hand {hand!r}; choose one of {HANDS}.")
    return hand


def plain(value):
    """value with numpy scalars and arrays turned into Python numbers and lists, so it is JSON-safe."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist") and type(value).__module__ == "numpy":
        return value.tolist()
    return value


def success(**measurements) -> SkillResult:
    return {"ok": True, "reason": None, "measurements": plain(measurements)}


def failure(code, sentence, **measurements) -> SkillResult:
    """A failed skill. The reason starts with a code the planner can act on."""
    if code not in REASON_CODES:
        raise ValueError(f"Unknown reason code {code!r}.")
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("A failure needs a plain sentence explaining it.")
    return {"ok": False, "reason": f"{code}: {sentence.strip()}", "measurements": plain(measurements)}


def reason_code(result):
    """The leading code of a failed result, or None for a success."""
    reason = result.get("reason")
    return None if reason is None else reason.split(":", 1)[0]


def validate_skill_result(result):
    if not isinstance(result, dict) or set(result) != {"ok", "reason", "measurements"}:
        raise ValueError("A skill result has exactly ok, reason and measurements.")
    if not isinstance(result["ok"], bool) or not isinstance(result["measurements"], dict):
        raise ValueError("ok must be a bool and measurements a dict.")
    if result["ok"] != (result["reason"] is None):
        raise ValueError("A success has no reason; a failure always has one.")
    if not result["ok"] and reason_code(result) not in REASON_CODES:
        raise ValueError(f"Unknown reason code in {result['reason']!r}.")
    return result


def _vector(value, length, name):
    if (not isinstance(value, list) or len(value) != length
            or not all(isinstance(v, (int, float)) for v in value)):
        raise ValueError(f"{name} must be a list of {length} numbers.")


def validate_object_state(state):
    if set(state) != set(ObjectState.__annotations__):
        raise ValueError(f"An object state has exactly {sorted(ObjectState.__annotations__)}.")
    if state["frame"] != FRAME:
        raise ValueError(f"Object states use the {FRAME!r} frame.")
    _vector(state["center_mm"], 3, "center_mm")
    _vector(state["size_mm"], 3, "size_mm")
    if any(v <= 0 for v in state["size_mm"]):
        raise ValueError("Object sizes must be positive.")
    return state


def validate_region(region):
    if set(region) != set(Region.__annotations__):
        raise ValueError(f"A region has exactly {sorted(Region.__annotations__)}.")
    _vector(region["center_mm"], 3, "center_mm")
    _vector(region["half_size_mm"], 2, "half_size_mm")
    return region


def to_mm(meters):
    return [round(1000*float(v), 2) for v in meters]


def to_m(millimeters):
    return [float(v)/1000 for v in millimeters]
