"""The simulated station a run-time model acts through when skills are offered.

SkillStation is both the `cameras` and the `service` that station_agent.run_episode
expects. It wraps a control surface (LiveSim, or the eval bench's traced station),
gives skills a robot-only view of the arms (ProprioSim), and reports objects only
through perception. It offers no low-level motion tools: every motion is a skill
call, and two query skills let the model think before it moves:

- can_reach(hand, xyz_mm, approach): the reach map's answer, without moving;
- check(object_id, goal, region_id, to_mm): the feasibility facts and a verdict.

capabilities() carries the embodiment card, so the model knows its own body:
reach, jaw range, payload, contact surfaces and wrist-roll limits.
"""

from contextlib import nullcontext
import time

from harness.contracts import HANDS, failure, success, to_mm
from harness.proprio import ProprioSim
from skills.context import SkillContext
from skills.registry import HAND, OBJECT_ID, REGION_ID, SKILLS, XYZ_MM, Registry, SkillSpec, _nullable, _params
from sim_assets.mujoco_station import CAMERAS
from world.embodiment import embodiment_card
from world.feasibility import assess
from world.reach_map import ReachMap


GOALS = ("pick", "place", "push")


def _query_skills(station):
    def can_reach(ctx, args):
        return station.reach.can_reach(args["hand"], [float(v) for v in args["xyz_mm"]], args["approach"])

    def check(ctx, args):
        snapshot = ctx.perception.snapshot()
        goal = {"kind": args["goal"]}
        if args["region_id"] is not None:
            region = next((r for r in snapshot["regions"] if r["id"] == args["region_id"]), None)
            if region is None:
                return failure("unknown_object", f"Perception has no region with id {args['region_id']!r} right now.")
            goal["region"] = region
        elif args["to_mm"] is not None:
            goal["to_mm"] = [float(v) for v in args["to_mm"]]
        try:
            verdict = assess(snapshot["objects"], args["object_id"], goal, station.card, station.reach)
        except ValueError as exc:
            return failure("precondition_failed", str(exc))
        return success(**verdict)

    return (
        SkillSpec("can_reach", "Ask whether one hand can reach a point, optionally pointing straight down. "
                               "Nothing moves.",
                  _params(hand=HAND, xyz_mm=XYZ_MM,
                          approach=_nullable({"type": "string", "enum": ["down"]})),
                  "None.", "Reports whether the point is inside that hand's reach map.",
                  ("unreachable",), can_reach),
        SkillSpec("check", "Ask the self-model about an object and a goal: which hands reach it, whether it fits "
                           "the jaw, which pushes help, what blocks it, and a verdict (doable, two_hands, "
                           "needs_first_move, not_doable). Nothing moves; the verdict informs, you decide.",
                  _params(object_id=OBJECT_ID, goal={"type": "string", "enum": list(GOALS)},
                          region_id=_nullable(REGION_ID), to_mm=_nullable(XYZ_MM)),
                  "A place or push goal needs region_id or to_mm.",
                  "Returns facts, a verdict and a reason in measurements.",
                  ("unknown_object", "precondition_failed"), check),
    )


class SkillStation:
    """Cameras and service for run_episode in skills mode, over any LiveSim-like control surface."""

    def __init__(self, station, perception, *, reach=None, card=None):
        self.proprio = ProprioSim(station)
        self.perception = perception
        self.context = SkillContext(self.proprio, perception)
        self.reach = reach if reach is not None else ReachMap.load_or_build(self.proprio.model)
        self.card = card if card is not None else embodiment_card(self.proprio.model, self.reach)
        self.registry = Registry(SKILLS + _query_skills(self))

    # Service.
    def capabilities(self):
        return dict(engine="MuJoCo simulation, skills only", tools=[], hands={hand: [] for hand in HANDS},
                    perception=dict(source=self.perception.source,
                                    note="Object poses come from perception and carry uncertainty_mm; "
                                         "re-measure after any motion."),
                    embodiment=self.card)

    def state(self):
        diagnostics = self.proprio.diagnostics()
        snapshot = self.perception.snapshot()
        hands = {}
        for hand in HANDS:
            grip = diagnostics["grippers"][hand]
            held = self.context.holding.get(hand)
            hands[hand] = dict(tool_mm=to_mm(diagnostics["tool_xyz_m"][hand]),
                               fingertips_mm=to_mm(grip["tip_midpoint_world_m"]),
                               jaw_gap_mm=grip["tip_gap_mm"],
                               jaw_contact=[j for j in ("fixed", "moving") if grip[f"{j}_jaw_contact"]],
                               holding=None if held is None else held["object_id"],
                               joints_deg={k: round(v, 1) for k, v in diagnostics["joints"][hand].items()})
        return dict(sim_time_s=round(diagnostics["sim_time_s"], 2), hands=hands, objects=snapshot["objects"],
                    regions=snapshot["regions"], perception_source=snapshot["source"])

    def execute(self, action, folder):
        folder.mkdir(parents=True, exist_ok=True)
        return dict(status="unavailable", ok=False,
                    reason="This station offers skills only; use a skills decision.")

    # Cameras.
    def activity(self):
        return nullcontext()

    def read_timed(self):
        frames, _ = self.proprio.observe()
        return frames, dict.fromkeys(CAMERAS, time.monotonic())

    def check_health(self):
        return None
