"""Record a real-arm trial: the three cameras as continuous video, for sharing and as data.

The goal (2026-12-13): every trial is recorded, with all three cameras in sync and, on the same
screen, what the model said and did (top level), the skill calls and their results (middle) and the
joint readings (bottom). eval.video composes that screen afterwards from what this module and the
bench write.

During a trial the recorder owns the cameras. For each one it writes:
- every frame to video/<name>.mp4, with each frame's time (Unix seconds) on a line of video/<name>.times;
- the newest frame to live/<name>.jpg.

The bench reads live/<name>.jpg instead of opening the camera (perception.tower.camera, when
BENCH_LIVE_DIR is set), so the two never fight over a device. The recorder stops when live/RUNNING is
deleted, or on SIGTERM.

  python -m eval.recorder <trial folder>   # agent_trial starts it
"""
from __future__ import annotations

import os
import signal
import sys
import threading
import time
from pathlib import Path

import cv2



def station_cameras():
    """Each camera's device index, from the station file (as in harness.real_bench)."""
    from world import station as stations
    return {name: cam.device for name, cam in stations.current().cameras.items()}
FPS = 10.0
RETRY_S = 5.0


def _open(index):
    from perception import tower
    return tower.Tower(index)


def _frame(cam):
    """The next frame. Tower.read() skips buffered frames to get a fresh one, which a continuous reader
    does not need (and which would cut three cameras to about 2 frames a second)."""
    cap = getattr(cam, "cap", None)
    if cap is None:
        return cam.read()
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("The camera stopped giving pictures.")
    return frame


def record(folder, *, cameras=None, fps=FPS, opener=_open, max_s=None, retry_s=RETRY_S, first_tries=3):
    """Record until live/RUNNING goes away (or max_s). Returns {camera: frames written}.
    A camera that will not open, or stops giving pictures, is marked video/<name>.missing and tried again
    every retry_s seconds; the others keep recording. (2026-12-13: the tower camera, just let go by
    another program, failed once at the start and the whole trial went without it.)"""
    folder = Path(folder)
    live, video = folder / "live", folder / "video"
    live.mkdir(parents=True, exist_ok=True)
    video.mkdir(parents=True, exist_ok=True)
    running = live / "RUNNING"
    running.write_text(str(os.getpid()))
    stop = {"now": False}
    if threading.current_thread() is threading.main_thread():   # a recorder run as its own process
        signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    wanted = dict(cameras or station_cameras())
    cams, writers, times, counts, next_try = {}, {}, {}, {}, {}

    def try_open(name):
        try:
            cams[name] = opener(wanted[name])
            (video / f"{name}.missing").unlink(missing_ok=True)
        except Exception as error:  # noqa: BLE001 - a missing camera is recorded as missing, and retried
            (video / f"{name}.missing").write_text(f"{error} (trying again every {retry_s:g} s)")
            next_try[name] = time.time() + retry_s

    def lost(name, error):
        try:
            cams.pop(name).close()
        except Exception:  # noqa: BLE001
            pass
        (video / f"{name}.missing").write_text(f"{error} (trying again every {retry_s:g} s)")
        next_try[name] = time.time() + retry_s

    for name in wanted:
        for attempt in range(first_tries):                  # a camera just let go can take a moment
            try_open(name)
            if name in cams or attempt == first_tries - 1:
                break
            time.sleep(1.0)
    started = time.time()
    try:
        while running.exists() and not stop["now"] and (max_s is None or time.time() - started < max_s):
            tick = time.time()
            for name in wanted:
                if name not in cams:
                    if time.time() >= next_try.get(name, 0.0):
                        try_open(name)
                    continue
                try:
                    frame = _frame(cams[name])
                except Exception as error:  # noqa: BLE001 - one camera failing must not stop the others
                    lost(name, error)
                    continue
                now = time.time()
                if name not in writers:
                    h, w = frame.shape[:2]
                    writers[name] = cv2.VideoWriter(str(video / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                    fps, (w, h))
                    times[name] = open(video / f"{name}.times", "a")
                    counts[name] = 0
                writers[name].write(frame)
                times[name].write(f"{now:.3f}\n")
                counts[name] += 1
                tmp = live / f".{name}.jpg"
                cv2.imwrite(str(tmp), frame)
                os.replace(tmp, live / f"{name}.jpg")
            for handle in times.values():
                handle.flush()
            time.sleep(max(0.0, 1.0 / fps - (time.time() - tick)))
    finally:
        for writer in writers.values():
            writer.release()
        for handle in times.values():
            handle.close()
        for cam in cams.values():
            cam.close()
        running.unlink(missing_ok=True)
    return counts


def wait_until_live(folder, names, timeout_s=15.0):
    """True once every named camera has a live frame (the recorder is up)."""
    live = Path(folder) / "live"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if all((live / f"{name}.jpg").exists() for name in names):
            return True
        time.sleep(0.2)
    return False


def stop(folder):
    (Path(folder) / "live" / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    print(record(sys.argv[1]))
