"""Recording an ordinary session (./so101 record): the bench's part, the agent apps' session files, and one
whole twin session through to its video."""
import json
import os
import time
import types

import pytest

from eval import transcripts, video
from harness import real_bench


def _iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1000):03d}Z"


def test_the_bench_joins_an_open_session_and_never_inside_a_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(real_bench, "SESSIONS", tmp_path)
    monkeypatch.delenv("BENCH_TRIAL", raising=False)
    monkeypatch.delenv("BENCH_LIVE_DIR", raising=False)
    monkeypatch.delenv("BENCH_TELEMETRY", raising=False)
    assert real_bench.session() is None
    folder = tmp_path / "s1"
    (folder / "live").mkdir(parents=True)
    (folder / "session.json").write_text(json.dumps(dict(started=1.0, kind="real")))
    (tmp_path / "current").write_text(str(folder))
    opened = real_bench.session()
    assert opened["folder"] == folder and opened["kind"] == "real"
    assert not real_bench.use_session(opened, twin=False)          # the recorder isn't running
    (folder / "live" / "RUNNING").write_text("1")
    assert not real_bench.use_session(opened, twin=True)           # the twin has its own cameras
    assert real_bench.use_session(opened, twin=False)
    assert os.environ["BENCH_LIVE_DIR"] == str(folder / "live")
    assert os.environ["BENCH_TELEMETRY"] == str(folder / "telemetry.jsonl")
    monkeypatch.setenv("BENCH_TRIAL", str(tmp_path / "trial"))
    assert real_bench.session() is None                            # a trial keeps its own record
    monkeypatch.delenv("BENCH_TRIAL")
    (folder / "session.json").write_text(json.dumps(dict(started=1.0, kind="real", stopped=2.0)))
    assert real_bench.session() is None


def test_a_claude_code_session_file_gives_what_was_asked_said_and_run():
    t = 1_800_000_000.0
    rows = [
        dict(uuid="1", timestamp=_iso(t), message=dict(role="user", content="Put the tube in the box")),
        dict(uuid="2", timestamp=_iso(t + 1), message=dict(role="user", content="<system-reminder>not the person</system-reminder>")),
        dict(uuid="3", timestamp=_iso(t + 2), message=dict(role="assistant", model="some-model", content=[
            dict(type="thinking", thinking=""), dict(type="text", text="Looking at the table."),
            dict(type="tool_use", name="Bash", input=dict(command="./so101 look"))])),
        dict(uuid="3", timestamp=_iso(t + 2), message=dict(role="assistant", content=[dict(type="text", text="a repeat")])),
        dict(uuid="4", timestamp=_iso(t + 3), message=dict(role="user", content=[dict(type="tool_result", content="{}")])),
        dict(uuid="5", timestamp=_iso(t + 900), message=dict(role="assistant", content=[dict(type="text", text="much later")])),
    ]
    timeline, model = transcripts.claude_code(rows, t - 10, t + 60)
    assert model == "some-model"
    assert [(kind, text) for _, kind, text in timeline] == [
        ("asks", "Put the tube in the box"), ("says", "Looking at the table."), ("runs", "./so101 look")]


def test_a_codex_session_file_gives_the_same():
    t = 1_800_000_000.0
    def done(at, item):
        return dict(timestamp=_iso(at), type="event_msg", payload=dict(type="item_completed", item=item, started_at_ms=int(at * 1000)))
    rows = [
        dict(timestamp=_iso(t), type="turn_context", payload=dict(model="a-codex-model")),
        dict(timestamp=_iso(t), type="response_item", payload=dict(type="message", role="user", content=[dict(text="Stack the bowls")])),
        done(t + 1, dict(type="Reasoning", summary_text=[])),
        done(t + 2, dict(type="CommandExecution", command=["/bin/zsh"], parsed_cmd=[dict(cmd="./so101 look")])),
        done(t + 3, dict(type="AgentMessage", content=[dict(text="Two bowls are upright.")])),
        done(t + 4, dict(type="ImageView", path="file:///x.jpg")),
    ]
    timeline, model = transcripts.codex(rows, t - 10, t + 60)
    assert model == "a-codex-model"
    assert [(kind, text) for _, kind, text in timeline] == [
        ("asks", "Stack the bowls"), ("runs", "./so101 look"), ("says", "Two bowls are upright.")]


def test_find_picks_the_session_that_ran_the_kit_and_keeps_the_last_request(tmp_path, monkeypatch):
    t = time.time() - 300
    project = tmp_path / "claude" / "-some-folder"
    project.mkdir(parents=True)
    def write(name, rows):
        (project / name).write_text("\n".join(json.dumps(r) for r in rows))
    write("other.jsonl", [dict(uuid="a", timestamp=_iso(t + 5), message=dict(role="assistant", content=[
        dict(type="tool_use", name="Bash", input=dict(command="ls"))]))])
    write("kit.jsonl", [
        dict(uuid="0", timestamp=_iso(t - 600), message=dict(role="user", content="an older request")),
        dict(uuid="1", timestamp=_iso(t - 40), message=dict(role="user", content="Put the tube in the box")),
        dict(uuid="2", timestamp=_iso(t - 30), message=dict(role="assistant", content=[dict(type="text", text="planning, before the recording")])),
        dict(uuid="3", timestamp=_iso(t + 5), message=dict(role="assistant", model="m", content=[
            dict(type="tool_use", name="Bash", input=dict(command="./so101 look"))])),
    ])
    monkeypatch.setattr(transcripts, "CLAUDE_PROJECTS", tmp_path / "claude")
    monkeypatch.setattr(transcripts, "CODEX_SESSIONS", tmp_path / "none")
    found = transcripts.find(t, t + 60)
    assert found["app"] == "Claude Code" and found["commands"] == 1 and found["model"] == "m"
    assert [(kind, text) for _, kind, text in found["timeline"]] == [("asks", "Put the tube in the box"), ("runs", "./so101 look")]
    assert transcripts.find(t + 3000, t + 3060) is None


def test_commands_are_shown_short():
    calls = json.dumps([dict(skill="carry", hand="left", px=[1, 2]), dict(skill="fold", hand="left")])
    assert video._short_command(f"SO101_PYTHON=/x/python ./so101 run --calls '{calls}'") == "./so101 run carry(left), fold(left)"
    assert video._short_command("./so101 --twin look") == "./so101 --twin look"
    long = video._short_command("python3 - <<'EOF'\n" + "skill = 1\n" * 60)
    assert len(long) <= 113 and "run" not in long


def test_a_move_on_its_way_logs_its_commanded_goal(tmp_path, monkeypatch):
    from motion import real_arm
    log = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("BENCH_TELEMETRY", str(log))
    arm = types.SimpleNamespace(hand="left", goal={"shoulder_pan": 12.345, "gripper": 0.0}, holding=False)
    real_arm.RealArm._telemetry_goal(arm)
    real_arm.RealArm._telemetry_goal(arm)                         # too soon after the first: not written
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["goal"] == {"shoulder_pan": 12.3, "gripper": 0.0} and "q" not in rows[0]


@pytest.mark.mujoco
def test_a_recorded_twin_session_logs_its_commands_and_makes_the_video(tmp_path, monkeypatch, capsys):
    from eval import session
    monkeypatch.setattr(real_bench, "ROOT", tmp_path)
    monkeypatch.setattr(real_bench, "SESSIONS", tmp_path / "sessions")
    monkeypatch.delenv("BENCH_TRIAL", raising=False)
    started = session.start(twin=True, name="test")
    assert started["ok"] and not session.start(twin=True)["ok"]      # one at a time
    state = ["--twin", "--twin-state", str(tmp_path / "twin")]
    real_bench.main([*state, "--fresh", "look"])
    real_bench.main([*state, "run", "--calls", json.dumps([dict(skill="joints", hand="left", by=dict(wrist_roll=20))]), "--fold"])
    assert session.status()["commands"] == 2
    said = dict(timeline=[(time.time() - 1, "asks", "Wave the left wrist"), (time.time(), "runs", "./so101 --twin look")],
                model="a-model", app="Claude Code", commands=1)
    monkeypatch.setattr(transcripts, "find", lambda start, end: said)
    stopped = session.stop()
    capsys.readouterr()
    folder = tmp_path / "sessions" / os.path.basename(started["folder"])
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    assert [e["command"] for e in events] == ["look", "run"] and all(e["twin"] for e in events)
    assert events[1]["results"][0]["ok"]
    info = json.loads((folder / "session.json").read_text())
    assert info["stopped"] and info["model"] == "a-model" and info["task"]["instruction"] == "Wave the left wrist"
    import cv2
    clip = cv2.VideoCapture(stopped["video"])
    assert int(clip.get(cv2.CAP_PROP_FRAME_COUNT)) > 5
    assert real_bench.session() is None and not session.status()["recording"]
