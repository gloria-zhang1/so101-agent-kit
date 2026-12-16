"""The real evaluation set v1-lite (the owner, 2026-12-13): five tasks, four trials each over two sittings,
run through the trial launcher and tracked by task. Offline: no cameras, motors or model calls."""
import argparse
import json

import pytest

from eval import agent_trial


def test_the_set_asks_for_four_trials_of_each_task_over_two_sittings():
    spec = agent_trial.eval_set()
    slots = agent_trial.eval_slots(spec)
    assert len(spec["tasks"]) == 5 and len(slots) == 20
    for task in spec["tasks"]:
        mine = [s for s in slots if s["task"] == task["id"]]
        assert len(mine) == 4 and sorted(s["setup"] for s in mine) == ["A", "A", "B", "B"]
    assert [s["sitting"] for s in slots].count(1) == 10
    assert {s["step"] for s in slots} == {1, 2, 3, 4, 5}


def _args(**kw):
    base = dict(eval_task="t3", setup="B", set=None, twin=False, step=None, task=None, tools="raw", minutes=5,
                note=None, seed=None, level=1)
    return argparse.Namespace(**{**base, **kw})


def test_an_eval_task_fills_the_step_instruction_and_tool_level():
    args = _args()
    tag = agent_trial._from_eval_set(args)
    assert tag == dict(set="real eval v1-lite", task="t3", setup="B")
    assert args.step == 3 and "Leave everything else" in args.task
    assert args.tools == "skills" and args.minutes == 20 and args.note.startswith("real eval v1-lite t3B")


@pytest.mark.parametrize("change", [dict(setup="C"), dict(eval_task="t9")])
def test_an_eval_task_refuses_a_wrong_setup_or_task(change):
    with pytest.raises(SystemExit):
        agent_trial._from_eval_set(_args(**change))


def test_an_eval_task_on_the_twin_builds_its_table_and_grades_from_truth():
    args = _args(twin=True, seed=1)
    tag = agent_trial._from_eval_set(args)
    assert tag == dict(set="twin eval v1-lite", task="t3", setup="B", seed=1, level=1)
    scene, task = args.prepared
    assert task["targets"] == {"lipstick": "white_box"} and "pen" in task["others"]
    assert {o["id"] for o in scene["objects"]} >= {"lipstick", "white_box", "pen", "candle_cup", "snack_packet"}
    assert all(o["reachable_by"] for o in scene["objects"])


def test_the_twin_grade_holds_items_to_15_mm_containers_to_20_and_nothing_tipped():
    from eval import twin_eval
    from eval.real_tasks import grade_twin
    _, task = twin_eval.scene("t3", "A", 0, level=2)
    assert set(task["containers"]) == {"white_box"}
    before = {name: dict(board_mm=[0.0, 0.0, 0.0], tilt_deg=0.0) for name in ["lipstick", *task["others"]]}

    def grade(**changes):
        after = {name: dict(spec) for name, spec in before.items()}
        after["lipstick"] = dict(board_mm=[150.0, 0.0, 0.0], tilt_deg=0.0, inside="white_box")
        for name, change in changes.items():
            after[name] = {**after[name], **change}
        return grade_twin(task, before, after)

    assert grade()["strict"]
    assert not grade(pen=dict(board_mm=[17.0, 0.0, 0.0]))["strict"]              # an item: 15 mm
    assert grade(white_box=dict(board_mm=[17.0, 0.0, 0.0]))["strict"]            # a container: 20 mm
    knocked = grade(candle_cup=dict(tilt_deg=90.0))
    assert knocked["success"] and not knocked["strict"] and knocked["tipped"] == {"candle_cup": 90.0}


def _trial(root, name, task, setup, **extra):
    folder = root / name
    folder.mkdir(parents=True)
    info = {**dict(id=name, station="real", model="gpt-6.3-astra", tools="skills", step=1, status="finished",
                   counted=True, harness="h", eval=dict(set="real eval v1-lite", task=task, setup=setup)), **extra}
    (folder / "trial.json").write_text(json.dumps(info))


def test_the_schedule_marks_done_trials_and_names_the_next(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(agent_trial, "TRIALS", tmp_path)
    _trial(tmp_path, "a", "t1", "A", person=dict(success=True, stage="placed"))
    _trial(tmp_path, "b", "t2", "A", grade=dict(success=False, stage="contact"))
    _trial(tmp_path, "c", "t3", "A", counted=False)                 # the model never started: not a trial
    out = agent_trial.schedule(argparse.Namespace(set=None))
    text = capsys.readouterr().out
    assert "2 of 20 trials run" in text
    assert "a: success, placed (person)" in text and "b: failed, contact (grade)" in text
    assert out["next"]["task"] == "t3" and out["next"]["setup"] == "A"
    assert "--eval-task t3 --setup A" in text


def test_the_report_adds_stages_reached_by_task(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(agent_trial, "TRIALS", tmp_path)
    _trial(tmp_path, "a", "t1", "A", person=dict(success=True, stage="placed"))
    _trial(tmp_path, "b", "t1", "B", person=dict(success=False, stage="grasp and carry"))
    agent_trial.report(argparse.Namespace())
    text = capsys.readouterr().out
    assert "| t1 | Put the lipstick into the white box. | 2/4 | 1/2 | placed, grasp and carry |" in text


def test_the_step_up_tables_are_harder_versions_of_the_same_tasks():
    from eval import twin_eval
    args = _args(eval_task="t1", setup="A", twin=True, seed=0, level=2)
    tag = agent_trial._from_eval_set(args)
    assert tag["set"] == "twin eval v1-plus" and tag["level"] == 2
    scene, task = args.prepared
    reach = {o["id"]: o["reachable_by"] for o in scene["objects"]}
    assert reach["lipstick"] == ["left"] and reach["white_box"] == ["right"]     # one hand cannot do it alone
    for t in ("t1", "t2", "t3", "t4", "t5"):
        for setup in ("A", "B"):
            built, _ = twin_eval.scene(t, setup, 1, level=2)
            assert all(o["reachable_by"] for o in built["objects"]), (t, setup)


def test_trials_started_together_get_their_own_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_trial, "TRIALS", tmp_path / "trials")
    monkeypatch.setattr(agent_trial, "harness_version", lambda: "h")
    monkeypatch.setattr(agent_trial, "prompt", lambda info: "prompt")
    monkeypatch.setattr(agent_trial.time, "strftime", lambda fmt, *a: "20261214-040000")   # all in one second
    from eval import twin_eval
    made = [agent_trial.create(agent="script", model="m", tools="skills", step=1, station="twin", seed=0,
                               prepared=twin_eval.scene("t1", setup, 0)) for setup in ("A", "B", "B")]
    names = [f.name for f in made]
    assert len(set(names)) == 3 and "-t1A-" in names[0] and "-t1B-" in names[1] and names[2].endswith(".1")
