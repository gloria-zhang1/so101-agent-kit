"""The perception interface every object source implements.

Skills and planners ask perception where things are; they never read the
simulator directly. In Phases 1-2 the source is OraclePerception (noisy
simulator positions, labelled "sim-oracle"). Phase 3 swaps in camera/ArUco
perception behind the same interface.
"""

from typing import Protocol, TypedDict

from harness.contracts import ObjectState, Region


class Snapshot(TypedDict):
    stamp_s: float
    frame: str
    source: str
    objects: list[ObjectState]
    regions: list[Region]


class Perception(Protocol):
    source: str

    def snapshot(self) -> Snapshot:
        """Every object and region currently perceived."""

    def track(self, object_id: str) -> ObjectState | None:
        """A fresh measurement of one object, or None if it is not perceived now."""
