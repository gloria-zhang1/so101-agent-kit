"""One shareable video of a trial: the three cameras in sync, with what the model said and ran (top
level), the bench calls and their results (middle) and the joint readings (bottom).

Sources, all in the trial folder:
- video/<camera>.mp4 and .times from eval.recorder. Without them (twin trials, trials from before the
  recorder), the bench's own photos in runs/*/ stand in, each held until the next.
- agent-timed.jsonl: Codex's JSON events with the time each arrived. Older trials only have
  agent.jsonl; their events are then placed by matching each `./bench` command to the bench's own
  log, in order.
- events.jsonl: every bench command (time, duration, calls, results).
- telemetry.jsonl: joint and jaw readings (eval.recorder sets this up through BENCH_TELEMETRY).

  .venv/bin/python -m eval.video runs/trials/<id> [--speed 4]

A recorded session (eval/session.py, `./so101 record`) has the same files, with session.json for trial.json
and agent-timeline.jsonl (what the person asked and the agent said, thought and ran, from the agent app's
own session file) for the Codex events. `./so101 record stop` and `./so101 record video` call compose() on
its folder.
"""
from __future__ import annotations

import argparse
import bisect
import getpass
import json
import re
import socket
from pathlib import Path

import cv2
import numpy as np

CAMS = ("tower", "left_wrist", "right_wrist")
W, H = 1280, 720
FONT = cv2.FONT_HERSHEY_SIMPLEX
ROOT = Path(__file__).resolve().parents[1]
JOINTS = (("shoulder_pan", "pan"), ("shoulder_lift", "lift"), ("elbow_flex", "elbow"), ("wrist_flex", "w.flex"),
          ("wrist_roll", "w.roll"), ("gripper", "jaw"))


def _redact(text):
    """The video is for posting: no personal folders, user or computer names, or email addresses.
    Paths in the project become ./..., other home-folder paths ~/..., temporary folders [temp]."""
    text = str(text)
    for root in {str(ROOT), str(ROOT).replace("/Users/", "/System/Volumes/Data/Users/")}:
        text = text.replace(root, ".")
    text = re.sub(r"(/System/Volumes/Data)?/(Users|home)/[^/\s\"']+", "~", text)
    text = re.sub(r"(/private)?/(var/folders|tmp)/[^\s\"']*", "[temp]", text)
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "[email]", text)
    for name, label in ((getpass.getuser(), "[user]"), (socket.gethostname().split(".")[0], "[computer]")):
        if len(name) >= 3:
            text = re.sub(re.escape(name), label, text, flags=re.IGNORECASE)
    return text


def _lines(path):
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _ascii(text):
    return (str(text).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("–", "-").replace("—", "-").encode("ascii", "replace").decode())


class Frames:
    """One camera's pictures over time: a recorded video, or photos held until the next."""

    def __init__(self, times, source):
        self.times, self.source = times, source       # source: an mp4 path, or a list of photo paths
        self.cap, self.index, self.frame = None, -1, None

    @classmethod
    def from_video(cls, folder, name):
        mp4, times = folder / "video" / f"{name}.mp4", folder / "video" / f"{name}.times"
        if not mp4.exists() or not times.exists():
            return None
        return cls([float(t) for t in times.read_text().split()], mp4)

    @classmethod
    def from_photos(cls, folder, name, run_folders=()):
        """The bench's photos of this camera, and any raw snapshots of it (the `cameras` command saves
        camera<index>.jpg), each held until the next. run_folders: run folders kept elsewhere (a recorded
        session's events name them)."""
        from eval.recorder import station_cameras
        INDEX = station_cameras()
        photos = list(folder.glob(f"runs/*/*{name}.jpg"))
        if name in INDEX:
            photos += list(folder.glob(f"runs/*cameras/camera{INDEX[name]}.jpg"))
        for run in run_folders:
            photos += [p for p in Path(run).glob(f"*{name}.jpg")]
            if name in INDEX and str(run).endswith("cameras"):
                photos += list(Path(run).glob(f"camera{INDEX[name]}.jpg"))
        photos = sorted(photos, key=lambda p: p.stat().st_mtime)
        if not photos:
            return None
        return cls([p.stat().st_mtime for p in photos], photos)

    def at(self, t):
        want = bisect.bisect_right(self.times, t) - 1
        if want < 0:
            return None
        if isinstance(self.source, list):
            if want != self.index:
                self.index, self.frame = want, cv2.imread(str(self.source[want]))
            return self.frame
        if self.cap is None:
            self.cap = cv2.VideoCapture(str(self.source))
        while self.index < want:
            ok, frame = self.cap.read()
            if not ok:
                break
            self.index, self.frame = self.index + 1, frame
        return self.frame


def _merged(video, photos):
    """The recorded video where there is one, and photos for the stretches it does not cover (a camera
    the recorder got late, or never)."""
    if video is None or photos is None:
        return video or photos
    return _Patched(video, photos)


class _Patched:
    def __init__(self, video, photos):
        self.video, self.photos = video, photos
        self.times = sorted(video.times + photos.times)
        self.gap_s = 1.0                                   # a video frame older than this is a gap

    def at(self, t):
        k = bisect.bisect_right(self.video.times, t) - 1
        if k >= 0 and t - self.video.times[k] <= self.gap_s:
            return self.video.at(t)
        return self.photos.at(t) if self.photos.at(t) is not None else self.video.at(t)


def agent_timeline(folder, bench_events):
    """[(t, kind, text)] of what the model said and ran (and, in a recorded session, what the person asked)."""
    ready = _lines(folder / "agent-timeline.jsonl")          # a recorded session: eval.transcripts wrote it
    if ready:
        return sorted(((e["t"], e["kind"], _short_command(e["text"]) if e["kind"] == "runs" else e["text"])
                       for e in ready), key=lambda x: x[0])
    timed = _lines(folder / "agent-timed.jsonl")
    items = [(e["t"], e["event"]) for e in timed if "event" in e]
    if not items:                                      # an older trial: place events by the bench log
        raw = _lines(folder / "agent.jsonl")
        bench_times = [e["t"] for e in bench_events]
        start = bench_times[0] - 5 if bench_times else 0.0
        k, last = 0, start
        for event in raw:
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "command_execution" \
                    and "bench" in item.get("command", "") and k < len(bench_times):
                last = bench_times[k] + 0.5
                k += 1
            else:
                last += 0.01
            items.append((last, event))
    out = []
    for t, event in items:
        item = event.get("item") or {}
        if event.get("type") != "item.completed":
            continue
        if item.get("type") == "agent_message":
            out.append((t, "says", item.get("text", "")))
        elif item.get("type") == "reasoning":
            out.append((t, "thinks", item.get("text", "") or item.get("summary", "")))
        elif item.get("type") == "command_execution":
            out.append((t, "runs", _short_command(item.get("command", ""))))
    return sorted(out, key=lambda x: x[0])


def _short_command(command):
    """./bench run (or ./so101 run) with its skills by name, instead of the raw JSON."""
    command = re.sub(r"^/bin/\w+ -lc ", "", command).strip("\"'")
    tool = "./so101" if "so101" in command else "./bench" if "bench" in command else None
    if tool and re.search(r"\brun\b.*--calls", command, re.S):
        skills = re.findall(r'skill\W+(\w+)', command)
        hands = re.findall(r'hand\W+(left|right)', command)
        named = [f"{s}({h})" for s, h in zip(skills, hands)] if len(hands) == len(skills) else skills
        return f"{tool} run " + ", ".join(named)
    command = re.sub(r"^(?:[A-Z_][A-Z0-9_]*=\S+\s+)+", "", " ".join(command.split()))   # settings before the command
    return command[:110] + ("..." if len(command) > 110 else "")


def _width(text, size):
    return cv2.getTextSize(text, FONT, size, 1)[0][0]


def _fit(lines, max_px, size=0.45):
    """Redacted lines wrapped to a width in pixels, so text never runs into the next panel."""
    out = []
    for line in lines:
        words, row = _ascii(_redact(line)).split(" "), ""
        for word in words:
            while _width(word, size) > max_px:              # a long path or token: break it
                cut = max(1, int(len(word) * max_px / _width(word, size)) - 1)
                if row:
                    out.append(row)
                    row = ""
                out.append(word[:cut])
                word = word[cut:]
            trial = f"{row} {word}" if row else word
            if _width(trial, size) <= max_px:
                row = trial
            else:
                out.append(row)
                row = word
        out.append(row)
    return out


def _text(canvas, x, y, lines, colour=(235, 235, 235), size=0.45, step=17, limit=None):
    for i, line in enumerate(lines[:limit] if limit else lines):
        cv2.putText(canvas, _redact(line), (x, y + i * step), FONT, size, colour, 1, cv2.LINE_AA)


def _panel(canvas, x0, y0, x1, y1, title):
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (28, 28, 32), -1)
    cv2.putText(canvas, title, (x0 + 10, y0 + 20), FONT, 0.55, (120, 200, 255), 1, cv2.LINE_AA)


def compose(folder, out=None, *, fps=10.0, speed=1.0):
    """Write the trial video. speed > 1 plays faster than real time. Returns the video path."""
    folder = Path(folder)
    about = next((folder / n for n in ("trial.json", "session.json") if (folder / n).exists()), None)
    info = json.loads(about.read_text()) if about else {}
    recorded_session = about is not None and about.name == "session.json"
    bench = _lines(folder / "events.jsonl")
    run_folders = [e["folder"] for e in bench if e.get("folder")]
    agent = agent_timeline(folder, bench)
    telemetry = _lines(folder / "telemetry.jsonl")
    tele_t = [e["t"] for e in telemetry]
    cams = {name: _merged(Frames.from_video(folder, name), Frames.from_photos(folder, name, run_folders))
            for name in CAMS}
    stamps = [t for f in cams.values() if f for t in f.times] + [e["t"] for e in bench] + [a[0] for a in agent]
    if not stamps:
        raise ValueError(f"Nothing to show in {folder}.")
    start, end = min(stamps), max(stamps) + 3
    if recorded_session and info.get("started"):       # the recording's own span, and the request just before it
        asked = [when for when, kind, _ in agent if kind == "asks" and when < info["started"]]
        start = max(start, min([info["started"] - 2] + asked[-1:]))
        end = min(end, (info.get("stopped") or end) + 2)
    out = Path(out) if out else folder / ("session.mp4" if recorded_session else "trial.mp4")
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    task = (info.get("task") or {}).get("instruction", "")
    who = (f"{info.get('model') or 'a session'} via {info.get('agent') or 'a terminal'}, {info.get('kind', '')}"
           if recorded_session else
           f"{info.get('model', '')} via {info.get('agent', '')}, tool level {info.get('tools', '')}")
    t, frames = start, 0
    while t <= end:
        canvas = np.zeros((H, W, 3), np.uint8)
        for name, (x, y, w, h) in dict(tower=(0, 0, 640, 480), left_wrist=(640, 0, 320, 240),
                                       right_wrist=(960, 0, 320, 240)).items():
            frame = cams[name].at(t) if cams[name] else None
            if frame is not None:
                canvas[y:y + h, x:x + w] = cv2.resize(frame, (w, h))
            cv2.putText(canvas, name.replace("_", " "), (x + 8, y + 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        # Top level: the model.
        _panel(canvas, 640, 240, 1280, 520, f"{info.get('model') or 'model'}: what it says and runs")
        said = [f"[{'person' if kind == 'asks' else kind}] {text.replace('**', '')}"
                for when, kind, text in agent if when <= t][-6:]
        _text(canvas, 650, 284, _fit(said, 615)[-13:])
        # Middle: the bench.
        _panel(canvas, 640, 520, 1280, 720, "bench: skill calls and results")
        done = [e for e in bench if e["t"] <= t][-3:]
        rows = []
        for e in done:
            running = t < e["t"] + e.get("s", 0)
            name = e["command"] + (f" {e['step']}" if e.get("step") else "") + (" (twin)" if e.get("twin") else "") + \
                (" (running)" if running else "" if e.get("ok") is None else " ok" if e["ok"] else " failed")
            rows.append(f"{name}: " + ", ".join(
                f"{r.get('skill')} {'ok' if r.get('ok') else (r.get('reason') or 'failed').split(':')[0]}"
                for r in e.get("results", [])) if e.get("results") else name)
        _text(canvas, 650, 564, _fit(rows, 615)[-8:])
        # Bottom: the joints, as a table that fits its panel.
        _panel(canvas, 0, 480, 640, 720, "joints (degrees) and jaw (0-100)")
        k = bisect.bisect_right(tele_t, t)
        latest = {}
        for e in telemetry[max(0, k - 40):k]:
            latest[e["hand"]] = e
        if latest:
            columns = [10] + [80 + 72 * i for i in range(len(JOINTS))] + [80 + 72 * len(JOINTS)]
            header = ["hand"] + [short for _, short in JOINTS] + ["holding"]
            for x, label in zip(columns, header):
                _text(canvas, x, 527, [label], colour=(160, 160, 170))
            for row, hand in enumerate(("left", "right")):
                e = latest.get(hand)
                if not e:
                    continue
                read = e.get("q") or e.get("goal") or {}        # while a move is on its way: the commanded goal
                cells = [hand] + [f"{read[j]:6.1f}" if j in read else "-" for j, _ in JOINTS] + \
                        ["yes" if e.get("holding") else "no"]
                for x, cell in zip(columns, cells):
                    _text(canvas, x, 549 + 20 * row, [cell])
        else:
            _text(canvas, 10, 527, ["(no joint log: the twin, or nothing has moved yet)"])
        _text(canvas, 10, 672, _fit([task], 615)[:2], colour=(255, 220, 140))
        _text(canvas, 10, 710, _fit([f"{who}   t = {t - start:6.1f} s"], 615)[:1], colour=(180, 180, 180))
        writer.write(canvas)
        frames += 1
        t += speed / fps
    writer.release()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trial")
    p.add_argument("--speed", type=float, default=1.0, help="2 = twice real time")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--out")
    args = p.parse_args(argv)
    path = compose(args.trial, args.out, fps=args.fps, speed=args.speed)
    print(path)
    return path


if __name__ == "__main__":
    main()
