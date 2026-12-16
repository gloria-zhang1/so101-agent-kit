"""What a skill may use: the station, perception, the hand coordinator, and what each hand holds."""

from dataclasses import dataclass, field
from typing import Any, Callable

from motion.hands import HandMux


@dataclass
class SkillContext:
    """Shared state for one episode.

    Skills check their postconditions with perception (`perception.track`) and
    proprioception (`sim.diagnostics()`: joints, fingertip gap, jaw contact),
    never with simulator ground truth.
    """

    sim: Any
    perception: Any
    mux: HandMux = None
    stop_check: Callable[[], bool] | None = None
    holding: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mux is None:
            self.mux = HandMux(self.sim)

    def gripper(self, hand):
        return self.sim.diagnostics()["grippers"][hand]

    def gap_mm(self, hand):
        return float(self.gripper(hand)["tip_gap_mm"])

    def jaw_contacts(self, hand):
        feedback = self.gripper(hand)
        return [jaw for jaw in ("fixed", "moving") if feedback[f"{jaw}_jaw_contact"]]
