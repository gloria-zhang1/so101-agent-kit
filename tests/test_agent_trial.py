"""The trial launcher end to end on the station twin, with the scripted stand-in agent (no model):
tool levels are enforced before anything moves, truth is refused to the agent, every command is
logged, the twin grades itself, and the person's grade overrides the automatic one in the report."""
import json

import pytest

pytest.importorskip("mujoco")

from eval import agent_trial, real_tasks  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.fixture
def trials(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_trial, "TRIALS", tmp_path / "trials")
    return tmp_path


def _run(tmp_path, script, tools="skills", step=1, seed=0, max_calls=None):
    path = tmp_path / f"script-{tools}.json"
    path.write_text(json.dumps(script))
    return agent_trial.main(["run", "--agent", "script", "--script", str(path), "--model", "scripted",
                             "--tools", tools, "--step", str(step), "--seed", str(seed), "--twin", "--minutes", "5",
                             *(["--max-calls", str(max_calls)] if max_calls else [])])


def test_scenes_are_reproducible_and_reachable():
    for step in range(1, 6):
        scene, task = real_tasks.twin_scene(step, 3)
        assert real_tasks.twin_scene(step, 3)[0] == scene
        assert task["targets"] and all(o["reachable_by"] for o in scene["objects"])
        ids = {o["id"] for o in scene["objects"]}
        assert set(task["targets"]) | set(task["targets"].values()) <= ids


def test_scripted_put_in_box_is_graded_from_truth(trials):
    scene, task = real_tasks.twin_scene(1, 0)
    item = next(o for o in scene["objects"] if o["id"] in task["targets"])
    box = next(o for o in scene["objects"] if o["id"] == task["targets"][item["id"]])
    hand = "right" if "right" in set(item["reachable_by"]) & set(box["reachable_by"]) else "left"
    grasp = dict(skill="grasp", hand=hand, xyz_mm=[*item["board_mm"], 0], height_mm=item["size_mm"][2],
                 width_mm=item["size_mm"][0], across_deg=0)
    place = dict(skill="place", hand=hand, xyz_mm=[*box["board_mm"], 0], height_mm=box["size_mm"][2])
    script = dict(commands=[["look"], ["truth"], ["run", "--calls", json.dumps([grasp, place])]],
                  claim=dict(claim="done", furthest_stage="placed"))
    info = _run(trials, script)
    assert info["counted"] and info["status"] == "finished"
    assert info["claim"]["claim"] == "done"
    commands = info["did"]["commands"]
    assert commands == {"look": 1, "truth": 1, "run": 1}
    events = [json.loads(line) for line in open(f"{trials}/trials/{info['id']}/events.jsonl")]
    assert events[1]["command"] == "truth" and "grading only" in events[1]["refused"]
    # The twin's own grade, from true poses, independent of the claim.
    grade = info["grade"]
    assert grade["grader"] == "twin truth"
    assert grade["success"] == grade["items"][item["id"]]["placed"]
    if not grade["success"]:
        assert info["did"]["failures"], "a failed placement must show up as a failed skill or a wrong claim"

    agent_trial.main(["grade", info["id"], "--success", "no", "--stage", "object moved", "--note", "test"])
    agent_trial.main(["report"])
    report = (trials / "trials" / "report.md").read_text()
    assert f"| twin | scripted | skills | 1 | {info['harness']} | 1 | 0/1 |" in report


def test_tool_level_refuses_before_moving(trials):
    calls = [dict(skill="hover", hand="right", xyz_mm=[60, 0, 0], height_mm=20), dict(skill="grasp", hand="right",
                                                                                   xyz_mm=[60, 0, 0], height_mm=20)]
    script = dict(commands=[["where", "--px", "320", "300"], ["run", "--calls", json.dumps(calls)], ["state"]],
                  claim=dict(claim="gave_up"))
    info = _run(trials, script, tools="raw")
    events = [json.loads(line) for line in open(f"{trials}/trials/{info['id']}/events.jsonl")]
    assert [e["command"] for e in events] == ["where", "run", "state"]
    assert "not available at tool level 'raw'" in events[0]["refused"]
    assert events[1]["results"][0]["ok"] is False and "Nothing moved" in events[1]["results"][0]["reason"]
    assert events[1]["results"][0]["status"] == "refused"
    for thing, row in info["before"]["truth"].items():
        assert row["board_mm"] == pytest.approx(info["after"]["truth"][thing]["board_mm"], abs=0.5)


def test_the_call_budget_refuses_a_batch_past_it_before_anything_moves(trials):
    calls = [dict(skill="sense", hand="right"), dict(skill="sense", hand="right")]
    script = dict(commands=[["run", "--calls", json.dumps(calls[:1])], ["run", "--calls", json.dumps(calls)]],
                  claim=dict(claim="gave_up"))
    info = _run(trials, script, max_calls=2)
    events = [json.loads(line) for line in open(f"{trials}/trials/{info['id']}/events.jsonl")]
    assert events[0]["results"][0]["status"] == "ok"
    assert "budget is 2 calls and 1 are used" in events[1]["refused"]
    assert "Skill-call budget: 2 calls" in (trials / "trials" / info["id"] / "prompt.md").read_text()


def test_codex_tokens_and_cost_come_from_its_own_log(tmp_path, monkeypatch):
    folder = tmp_path / "trial"
    folder.mkdir()
    turns = [dict(type="turn.completed", usage=dict(input_tokens=1000, cached_input_tokens=800, output_tokens=50)),
             dict(type="item.completed"), dict(type="turn.completed", usage=dict(input_tokens=500, output_tokens=10))]
    (folder / "agent.jsonl").write_text("\n".join(json.dumps(t) for t in turns))
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps(dict(models={"m": dict(input_per_mtok=2.0, cached_input_per_mtok=0.5,
                                                        output_per_mtok=10.0)})))
    monkeypatch.setattr(agent_trial, "PRICES", prices)
    out = agent_trial.usage(folder, dict(model="m"))
    assert out["tokens"] == dict(input_tokens=1500, cached_input_tokens=800, output_tokens=60)
    assert out["cost_usd"] == pytest.approx(((1500 - 800) * 2.0 + 800 * 0.5 + 60 * 10.0) / 1e6)
    assert "cost_usd" not in agent_trial.usage(folder, dict(model="unpriced"))


def test_a_robodojo_rc_trial_is_graded_by_its_rubric_from_the_twin_record(trials):
    """RoboDojo-RC Tier 1 on the twin (eval/robodojo_twin.py): a grasp that lifts the pen is the rubric's 0.2."""
    from eval import robodojo_twin
    scene, _ = robodojo_twin.scene("cap_pen", 0)
    pen = next(o for o in scene["objects"] if o["id"] == "pen")
    across = (-pen["yaw_deg"] + 90) % 360                 # the jaw closes across the pen (table frame: y flipped)
    grasp = dict(skill="grasp", hand="right", xyz_mm=[*pen["board_mm"], 0], height_mm=8, width_mm=8,
                 across_deg=across)
    path = trials / "script-rc.json"
    path.write_text(json.dumps(dict(commands=[["run", "--calls", json.dumps([grasp])]],
                                    claim=dict(claim="partial"))))
    info = agent_trial.main(["run", "--agent", "script", "--script", str(path), "--model", "scripted",
                             "--tools", "skills", "--rc-task", "rc4", "--twin", "--minutes", "5"])
    grade = info["grade"]
    assert info["step"] == 14 and info["task"]["rc_task"] == "cap_pen"
    assert grade["grader"].startswith("twin truth") and grade["samples"] > 10
    assert grade["score"] == 0.2 and grade["picked_up"] and not grade["both_in_air"], grade
