"""Recorded trials as training episodes (plan step 9 groundwork), offline."""
import json

from eval import episodes


def _trial(folder, *, success=True):
    folder.mkdir(parents=True)
    (folder / "trial.json").write_text(json.dumps(dict(id=folder.name, task=dict(instruction="Put the thing in the box."),
                                                       model="m", station="real", person=dict(success=success, stage="placed"))))
    (folder / "video").mkdir()
    for cam in ("tower", "left_wrist"):
        (folder / "video" / f"{cam}.times").write_text("\n".join(f"{100 + k * 0.1:.3f}" for k in range(31)))
        (folder / "video" / f"{cam}.mp4").write_bytes(b"")
    lines = []
    for k in range(31):
        for hand, sign in (("left", -1), ("right", 1)):
            q = dict(shoulder_pan=sign * k, shoulder_lift=-100.0, elbow_flex=96.0, wrist_flex=70.0, wrist_roll=0.0, gripper=2.0)
            goal = {} if k < 5 else {**q, "shoulder_pan": sign * (k + 1)}
            lines.append(json.dumps(dict(t=100 + k * 0.1, hand=hand, q=q, goal=goal, holding=False)))
    (folder / "telemetry.jsonl").write_text("\n".join(lines))


def test_a_trial_becomes_one_episode_of_states_actions_and_frames(tmp_path):
    _trial(tmp_path / "trials" / "a")
    meta, steps = episodes.episode(tmp_path / "trials" / "a")
    assert meta["task"] == "Put the thing in the box." and meta["success"] is True and meta["cameras"] == ["left_wrist", "tower"]
    assert len(meta["joint_order"]) == 12 and 25 <= len(steps) <= 32
    early, late = steps[1], steps[20]
    assert early["action"] == early["state"]                          # no goal yet: the action is where it is
    assert late["action"][0] == late["state"][0] - 1                   # left pan sent one degree further
    assert late["frame"]["tower"] == 20


def test_export_keeps_only_graded_successes_when_asked(tmp_path):
    _trial(tmp_path / "trials" / "a")
    _trial(tmp_path / "trials" / "b", success=False)
    written = episodes.export(tmp_path / "trials", tmp_path / "out", graded_success=True)
    assert [m["trial"] for m in written] == ["a"]
    assert (tmp_path / "out" / "a" / "frames.jsonl").exists() and (tmp_path / "out" / "a" / "tower.mp4").is_symlink()
