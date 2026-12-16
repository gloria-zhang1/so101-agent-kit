"""Recorded trials as training episodes (plan step 9 groundwork): no rental, no installs, nothing moves.

Every real trial is recorded (eval.recorder): three camera videos with each frame's time, and the joint log
(telemetry.jsonl: each arm's measured joints `q` and commanded goals `goal`, about 10 times a second). A
learned grasp or policy would train on exactly this: what the cameras saw, where the arms were (state) and
where they were sent (action). This module lines those up on one clock and writes one episode per trial:

    <out>/<trial id>/frames.jsonl   one line per step: t, state (12), action (12), frame index per camera
    <out>/<trial id>/episode.json   task, model, the person's grade, cameras, joint names, step rate
    <out>/<trial id>/<camera>.mp4   the recorded videos (linked, not copied)

The order of state and action is left arm then right arm, each shoulder_pan, shoulder_lift, elbow_flex,
wrist_flex, wrist_roll, gripper (degrees; gripper 0-100). An arm with no goal yet (motors off) uses its
measured joints as the action. Converting to a LeRobot dataset needs `lerobot[dataset]`, which is not
installed here (installing it is the maintainer's call).

  .venv/bin/python -m eval.episodes runs/trials --out runs/episodes [--graded-success]
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
from pathlib import Path

HANDS = ("left", "right")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CAMERAS = ("tower", "left_wrist", "right_wrist")


def _lines(path):
    out = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _latest(series, t):
    """The last record at or before t (or the first one)."""
    k = bisect.bisect_right([r["t"] for r in series], t + 1e-6) - 1
    return series[max(k, 0)] if series else None


def episode(trial_folder, hz=10.0):
    """(meta, steps) for one recorded trial, or None when it has no joint log or no video."""
    folder = Path(trial_folder)
    info = json.loads((folder / "trial.json").read_text()) if (folder / "trial.json").exists() else {}
    log = _lines(folder / "telemetry.jsonl")
    per_hand = {hand: sorted((r for r in log if r.get("hand") == hand), key=lambda r: r["t"]) for hand in HANDS}
    times = {}
    for cam in CAMERAS:
        f = folder / "video" / f"{cam}.times"
        if f.exists():
            times[cam] = [float(v) for v in f.read_text().split()]
    if not log or not times:
        return None
    start = max(min(ts[0] for ts in times.values()), min(r["t"] for r in log))
    end = min(max(ts[-1] for ts in times.values()), max(r["t"] for r in log))
    steps = []
    for k in range(int((end - start) * hz + 1e-6) + 1):
        t = start + k / hz
        state, action = [], []
        for hand in HANDS:
            r = _latest(per_hand[hand], t)
            q = (r or {}).get("q") or {}
            goal = (r or {}).get("goal") or {}
            state += [float(q.get(j, 0.0)) for j in JOINTS]
            action += [float(goal.get(j, q.get(j, 0.0))) for j in JOINTS]
        frames = {cam: max(0, bisect.bisect_right(ts, t + 1e-6) - 1) for cam, ts in times.items()}
        steps.append(dict(t=round(t - start, 3), state=state, action=action, frame=frames))
    grade = info.get("person") or {}
    meta = dict(trial=info.get("id", folder.name), task=(info.get("task") or {}).get("instruction"),
                model=info.get("model"), station=info.get("station"), eval=info.get("eval"),
                success=grade.get("success"), stage=grade.get("stage"), graded_by="person" if grade else None,
                cameras=sorted(times), joint_order=[f"{hand}.{j}" for hand in HANDS for j in JOINTS],
                hz=hz, steps=len(steps), seconds=round(end - start, 1))
    return meta, steps


def export(trials_root, out, *, graded_success=False, hz=10.0):
    """Write every recorded trial under trials_root as an episode under out. Returns the episodes written."""
    out = Path(out)
    written = []
    for path in sorted(Path(trials_root).glob("*/trial.json")):
        folder = path.parent
        info = json.loads(path.read_text())
        if graded_success and not (info.get("person") or {}).get("success"):
            continue
        made = episode(folder, hz)
        if made is None:
            continue
        meta, steps = made
        target = out / folder.name
        target.mkdir(parents=True, exist_ok=True)
        (target / "episode.json").write_text(json.dumps(meta, indent=1))
        with open(target / "frames.jsonl", "w") as f:
            for step in steps:
                f.write(json.dumps(step) + "\n")
        for cam in meta["cameras"]:
            link = target / f"{cam}.mp4"
            if not link.exists():
                os.symlink((folder / "video" / f"{cam}.mp4").resolve(), link)
        written.append(meta)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trials", help="folder of trials (runs/trials)")
    p.add_argument("--out", default="runs/episodes")
    p.add_argument("--graded-success", action="store_true", help="only trials the person graded a success")
    p.add_argument("--hz", type=float, default=10.0)
    args = p.parse_args(argv)
    written = export(args.trials, args.out, graded_success=args.graded_success, hz=args.hz)
    print(json.dumps(dict(episodes=len(written), steps=sum(m["steps"] for m in written),
                          seconds=round(sum(m["seconds"] for m in written), 1), out=args.out), indent=1))
    return written


if __name__ == "__main__":
    main()
