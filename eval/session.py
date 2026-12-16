"""Record a session: `./so101 record start | stop | status | video`.

A recorded session keeps what a model-comparison trial keeps, for any agent app, or a person at a terminal:

  runs/sessions/<time>/
    video/<camera>.mp4   the three cameras, continuous and in step (real arms; eval.recorder)
    events.jsonl         every ./so101 command: what was asked, what came back, how long it took
    telemetry.jsonl      joint and jaw readings, and the commanded goals while a move is on its way
    session.json         when it started and stopped, twin or real, the agent app and model (once known)
    session.mp4          one screen: the cameras, what the person asked and the model said and ran, the
                         bench's calls and results, and the joints (eval.video); made by stop or video

It is also what makes the real arms quick to work with. While a session records, the bench takes its
pictures from the recorder's newest frames instead of opening the cameras for every command: about a second
instead of 7 to 10 (measured 2026-12-29). And only the shell that ran `record start` needs camera access:
on macOS an agent app's own shell often has none, so start the recording from a terminal that does.

  ./so101 record start          the real station: starts the recorder and waits for its first frames
  ./so101 record start --twin   the twin: no cameras to hold; commands and their photos are still logged
  ./so101 record stop           stops, and makes session.mp4 (--no-video to skip)
  ./so101 record status
  ./so101 record video [folder] makes (or remakes) the video; --speed 4 plays four times real time
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from eval import recorder
from harness import real_bench

ROOT = Path(__file__).resolve().parents[1]
CAMERA_ACCESS = ("No camera gave a picture. On macOS the shell that starts the recording needs camera access "
                 "(System Settings > Privacy & Security > Camera): an agent app's own shell often has none. Run "
                 "`./so101 record start` yourself in Terminal or iTerm (or the app's terminal panel), then go on.")


def _sessions():
    return real_bench.SESSIONS


def _info(folder):
    return json.loads((Path(folder) / "session.json").read_text())


def _write(folder, info):
    (Path(folder) / "session.json").write_text(json.dumps(info, indent=1))


def _alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def current():
    """The open session's folder, or None."""
    open_session = real_bench.session()
    return None if open_session is None else open_session["folder"]


def latest():
    """The session that started last."""
    started = {}
    for folder in _sessions().glob("*"):
        try:
            started[folder] = _info(folder)["started"]
        except (OSError, ValueError, KeyError):
            continue
    return max(started, key=started.get) if started else None


def start(twin=False, name=None, wait_s=20.0):
    folder = current()
    if folder is not None:
        print(f"Already recording: {folder}. Stop it first (./so101 record stop).")
        return dict(ok=False, folder=str(folder))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    folder = _sessions() / (stamp + (f"-{name}" if name else ""))
    folder.mkdir(parents=True)
    info = dict(started=time.time(), started_at=time.strftime("%Y-%m-%d %H:%M:%S"), kind="twin" if twin else "real")
    live = {}
    if not twin:
        cameras = recorder.station_cameras()
        with open(folder / "recorder.log", "w") as log:
            process = subprocess.Popen([sys.executable, "-m", "eval.recorder", str(folder)], cwd=ROOT, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        info["recorder_pid"] = process.pid
        deadline = time.time() + wait_s
        while time.time() < deadline and process.poll() is None:
            live = {n: (folder / "live" / f"{n}.jpg").exists() for n in cameras}
            if all(live.values()):
                break
            time.sleep(0.2)
        if not any(live.values()):            # nothing was recorded: end the recorder and leave no folder behind
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:   # it is still waiting on a camera that will not open
                process.kill()
            shutil.rmtree(folder, ignore_errors=True)
            print(CAMERA_ACCESS)
            return dict(ok=False, reason="no camera")
        info["cameras"] = sorted(n for n, ok in live.items() if ok)
    _write(folder, info)
    _sessions().mkdir(parents=True, exist_ok=True)
    (_sessions() / "current").write_text(str(folder))
    if twin:
        print(f"Recording this twin session: {folder}")
        print("Every ./so101 --twin command is logged with its photos. ./so101 record stop ends it and makes the video.")
    else:
        missing = sorted(n for n, ok in live.items() if not ok)
        print(f"Recording: {folder}")
        print(f"Cameras filming: {', '.join(info['cameras'])}" + (f"; not yet: {', '.join(missing)}" if missing else "") + ".")
        print("Every ./so101 command now takes its pictures from the recording (about a second each) and is logged. "
              "./so101 record stop ends it and makes the video.")
    return dict(ok=True, folder=str(folder), cameras=info.get("cameras", []))


def stop(video=True, speed=1.0):
    folder = current()
    if folder is None:
        print("Nothing is recording.")
        return dict(ok=False)
    info = _info(folder)
    recorder.stop(folder)
    pid = info.get("recorder_pid")
    deadline = time.time() + 8
    while pid and _alive(pid) and time.time() < deadline:      # let it close its video files
        time.sleep(0.2)
    if pid and _alive(pid):
        os.kill(int(pid), signal.SIGTERM)
    info["stopped"] = time.time()
    _write(folder, info)
    (_sessions() / "current").unlink(missing_ok=True)
    minutes = (info["stopped"] - info["started"]) / 60
    events = sum(1 for _ in open(folder / "events.jsonl")) if (folder / "events.jsonl").exists() else 0
    print(f"Stopped: {folder} ({minutes:.1f} minutes, {events} commands).")
    out = dict(ok=True, folder=str(folder), commands=events)
    if video and events:
        out["video"] = str(make_video(folder, speed=speed))
    elif video:
        print("No ./so101 command ran in it, so there is no video to make.")
    return out


def status():
    folder = current()
    if folder is None:
        last = latest()
        print("Not recording." + (f" The last session is {last}." if last else "") + " Start one with ./so101 record start.")
        return dict(recording=False)
    info = _info(folder)
    events = sum(1 for _ in open(folder / "events.jsonl")) if (folder / "events.jsonl").exists() else 0
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6
    running = info["kind"] == "twin" or (folder / "live" / "RUNNING").exists()
    print(f"Recording since {info['started_at']} ({info['kind']}): {folder}")
    print(f"  {events} commands logged, {size:.0f} MB on disk" + ("" if running else "; THE RECORDER HAS STOPPED: "
          "pictures now come from the cameras directly. ./so101 record stop, then start again."))
    if info["kind"] == "real":
        missing = sorted(p.stem for p in (folder / "video").glob("*.missing"))
        print(f"  cameras: {', '.join(info.get('cameras', []))}" + (f"; missing now: {', '.join(missing)}" if missing else ""))
    return dict(recording=True, folder=str(folder), commands=events, recorder_running=running)


def make_video(folder=None, speed=1.0, out=None):
    """session.mp4 for a session: finds the agent app's own record of what was said (eval.transcripts), then
    composes the screen (eval.video)."""
    from eval import transcripts, video
    folder = Path(folder) if folder else (current() or latest())
    if folder is None:
        raise SystemExit("No recorded session yet. Start one with ./so101 record start.")
    info = _info(folder)
    start, end = info["started"], info.get("stopped") or time.time()
    found = transcripts.find(start, end)
    if found:
        with open(folder / "agent-timeline.jsonl", "w") as f:
            for t, kind, text in found["timeline"]:
                f.write(json.dumps(dict(t=round(t, 2), kind=kind, text=text)) + "\n")
        info.update(agent=found["app"], model=found["model"] or info.get("model"))
        asked = [text for _, kind, text in found["timeline"] if kind == "asks"]
        if asked and not info.get("task"):
            info["task"] = dict(instruction=asked[0][:300])
        _write(folder, info)
        print(f"What the model said comes from its {found['app']} session ({found['commands']} kit commands in it).")
    else:
        print("No agent session file matched this recording, so the video shows the commands without the model's words.")
    path = video.compose(folder, out or folder / "session.mp4", speed=speed)
    print(f"Video: {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("start", help="start recording this session")
    p.add_argument("--twin", action="store_true", help="a twin session: no cameras to hold")
    p.add_argument("--name", help="a short word added to the session folder's name")
    p = sub.add_parser("stop", help="stop recording and make the video")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--speed", type=float, default=1.0, help="the video's speed: 4 = four times real time")
    sub.add_parser("status", help="is a session recording, and how much so far")
    p = sub.add_parser("video", help="make (or remake) a session's video")
    p.add_argument("folder", nargs="?", help="the session folder (default: the open one, else the last)")
    p.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.command == "start":
        return start(twin=args.twin, name=args.name)
    if args.command == "stop":
        return stop(video=not args.no_video, speed=args.speed)
    if args.command == "status":
        return status()
    return make_video(args.folder, speed=args.speed)


if __name__ == "__main__":
    main()
