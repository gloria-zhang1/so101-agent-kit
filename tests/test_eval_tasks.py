"""Sampled evaluation tasks: opaque ids, labels in instructions, poses in the band."""

import re

import numpy as np
import pytest

from eval.tasks import SUITES, TASKS, X_BAND, Y_BAND
from eval.ladder import STAGES
from sim_assets.objects import SceneSpec


SEEDS = range(25)


def test_core_suite_has_the_five_tasks():
    assert SUITES["core"] == ("touch_block", "push_block", "place_block", "slide_book", "unstack_book")
    for task in TASKS.values():
        assert set(task.required_stages) <= set(STAGES)
        assert {1, 6, 7} <= set(task.required_stages)
        assert task.goal_loose and task.goal_strict and task.budget_s > 0


@pytest.mark.parametrize("name", list(TASKS))
def test_samples_are_well_formed(name):
    task = TASKS[name]
    targets = set()
    for seed in SEEDS:
        scene, instruction, goal = task.sample(np.random.default_rng(seed))
        assert isinstance(scene, SceneSpec)
        ids = [o.id for o in scene.objects] + [r.id for r in scene.regions]
        labels = [o.label for o in scene.objects] + [r.label for r in scene.regions]
        assert len(set(labels)) == len(labels)
        assert all(re.fullmatch(r"o[1-9]", o.id) for o in scene.objects)
        assert all(re.fullmatch(r"z[1-9]", r.id) for r in scene.regions)
        # Instructions name things by label, never by id.
        assert not any(re.search(rf"\b{i}\b", instruction) for i in ids)
        by_id = {o.id: o for o in scene.objects}
        target = by_id[goal["target"]]
        assert target.label in instruction
        targets.add(goal["target"])
        if "region" in goal:
            region = next(r for r in scene.regions if r.id == goal["region"]["id"])
            assert region.label in instruction and list(region.center_m) == goal["region"]["center_m"]
        support = goal.get("support")
        distractors = [o for o in scene.objects if o.id not in (goal["target"], support)]
        assert 1 <= len(distractors) <= 2
        for o in scene.objects:
            if o.id == target.id and support is not None:
                continue   # rests on its support, near the support's centre
            assert X_BAND[0] <= o.center_m[0] <= X_BAND[1] and Y_BAND[0] <= o.center_m[1] <= Y_BAND[1]
    assert len(targets) > 1, "the target id should vary across seeds"


def test_sampling_is_reproducible():
    for task in TASKS.values():
        assert task.sample(np.random.default_rng(3)) == task.sample(np.random.default_rng(3))


def test_touch_says_everything_its_strict_stage_checks():
    # The strict stage needs the hand released at the end; in the first live run Astra
    # touched, stayed, and scored 6 because the instruction never said to withdraw.
    import numpy as np
    from eval.tasks import TASKS
    scene, instruction, goal = TASKS["touch_block"].sample(np.random.default_rng(0))
    assert instruction.startswith("Touch the ") and "move your hand away" in instruction
