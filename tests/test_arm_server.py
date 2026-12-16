"""The code tool level (harness/arm_server.py, harness/so101_client.py): the model's own Python drives the twin
through a held station; the safety layer stays underneath; every call is logged."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from eval import agent_trial, robodojo_twin  # noqa: E402
from harness import arm_server  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.fixture
def server(tmp_path):
    scene, _ = robodojo_twin.scene("cap_pen", 0)
    (tmp_path / "scene.json").write_text(json.dumps(scene))
    (tmp_path / "trial.json").write_text(json.dumps(dict(station="twin", scene=str(tmp_path / "scene.json"),
                                                         max_calls=None)))
    s = arm_server.ArmServer(tmp_path)
    yield s, scene
    s.close()


def _events(folder):
    return [json.loads(line) for line in (Path(folder) / "events.jsonl").read_text().splitlines()]


def test_state_moves_jaw_and_pictures(server):
    s, scene = server
    state = s.handle("state", {})
    assert state["ok"] and state["left"]["folded"] and not state["right"]["motors_on"]
    pen = next(o for o in scene["objects"] if o["id"] == "pen")
    x, y = pen["board_mm"]
    moved = s.handle("move_tip", dict(hand="right", x=x, y=y, height=60))
    assert moved["ok"], moved
    assert abs(moved["tip"]["x"] - x) < 8 and abs(moved["tip"]["y"] - y) < 8 and abs(moved["tip"]["height"] - 60) < 8
    assert s.handle("state", {})["right"]["motors_on"]                     # its first motion switched it on
    opened = s.handle("jaw", dict(hand="right", gap_mm=40))
    assert opened["ok"] and abs(opened["gap_mm"] - 40) < 8, opened
    closed = s.handle("close_jaw", dict(hand="right"))
    assert closed["ok"] and closed["grip"]["verdict"] in ("empty", "holding", "unconfirmed"), closed
    shot = s.handle("picture", dict(name="check"))
    assert shot["ok"] and all(Path(p).exists() for p in shot["photos"].values())
    assert set(shot["photos"]) >= {"tower", "left_wrist", "right_wrist", "tower_grid"}
    folded = s.handle("fold", dict(hand="right"))
    assert folded["ok"] and folded["folded"], folded
    after = s.handle("state", {})["right"]
    assert after["folded"] and not after["motors_on"], after                 # switched off, as the bench's fold
    assert s.handle("move_joints", dict(hand="right", by={"shoulder_pan": 3}))["ok"]   # and on again when moved


def test_pixels_and_table_points_round_trip(server):
    s, _ = server
    px = s.handle("table_to_pixel", dict(x=40, y=-60, height=30))
    back = s.handle("pixel_to_table", dict(u=px["u"], v=px["v"], height=30))
    assert abs(back["x"] - 40) < 1.5 and abs(back["y"] + 60) < 1.5, (px, back)


def test_the_body_keep_out_stays_underneath(server):
    """Both fingertips sent to one point: refused before moving, the reason names the parts."""
    s, _ = server
    point = dict(x=40, y=-60, height=60)
    result = s.handle("move_both", dict(left=point, right=point))
    assert not result["ok"] and result["status"] == "refused", result
    assert result["reason"].startswith("blocked") and "within" in result["reason"], result
    apart = s.handle("move_both", dict(left=dict(x=-60, y=-40, height=80), right=dict(x=140, y=-40, height=80)))
    assert apart["ok"], apart


def test_calls_are_logged_and_the_budget_holds(server, tmp_path):
    s, _ = server
    s.max_calls = 1
    s._serve(_request(s, "move_joints", dict(hand="left", by={"shoulder_pan": 5})))
    s._serve(_request(s, "move_joints", dict(hand="left", by={"shoulder_pan": 5})))
    s._serve(_request(s, "fly", {}))
    events = _events(tmp_path)
    assert [e["command"] for e in events] == ["code.move_joints", "code.move_joints", "code.fly"]
    assert events[0]["results"][0]["ok"] and events[1]["results"][0]["status"] == "refused"
    answers = sorted((tmp_path / "code").glob("*.done.json"))
    assert "budget" in json.loads(answers[1].read_text())["reason"]
    assert "Unknown operation" in json.loads(answers[2].read_text())["reason"]


def _request(s, op, args):
    path = s.inbox / f"{len(list(s.inbox.glob('*'))):04d}.req.json"
    path.write_text(json.dumps(dict(op=op, args=args)))
    return path


def test_a_code_level_trial_runs_its_python_and_is_graded(tmp_path, monkeypatch):
    """End to end through the launcher: the scripted stand-in agent runs Python that imports so101 and grasps
    the pen; ./bench is refused at this level; the trial is graded by the RoboDojo-RC rubric."""
    monkeypatch.setattr(agent_trial, "TRIALS", tmp_path / "trials")
    scene, _ = robodojo_twin.scene("cap_pen", 0)
    pen = next(o for o in scene["objects"] if o["id"] == "pen")
    x, y = pen["board_mm"]
    roll_note = "the solver's roll"
    code = f"""
import so101
so101.open_jaw("right", 40)
so101.move_tip("right", {x}, {y}, 60)
so101.move_tip("right", {x}, {y}, 2)
print(so101.close_jaw("right"))
print(so101.move_tip("right", {x}, {y}, 60))
"""
    path = tmp_path / "script-code.json"
    path.write_text(json.dumps(dict(commands=[["look"]], python=[code], claim=dict(claim="partial", note=roll_note))))
    info = agent_trial.main(["run", "--agent", "script", "--script", str(path), "--model", "scripted",
                             "--tools", "code", "--rc-task", "rc4", "--twin", "--minutes", "5"])
    folder = tmp_path / "trials" / info["id"]
    assert (folder / "so101.py").exists() and "so101.py" in (folder / "prompt.md").read_text()
    events = _events(folder)
    assert any(e.get("refused", "").startswith("at the code tool level") for e in events)   # ./bench look
    assert [e["command"] for e in events if e["command"].startswith("code.")][:2] == ["code.open_jaw", "code.move_tip"]
    assert info["did"]["skill_calls"] >= 4 and info["grade"]["samples"] > 10
    assert info["grade"]["score"] in (0.0, 0.2), info["grade"]               # whether the pen came up or not, graded
