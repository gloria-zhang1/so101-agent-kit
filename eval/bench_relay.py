"""A relay that lets a sandboxed run-time model use the bench and nothing else.

The agent's sandbox (Codex's, for example) blocks cameras, serial ports and graphics, so the bench
cannot run inside it. The agent's `./bench` is this module's client: it writes the arguments as a
request file in the trial folder (the one place the sandbox may write) and waits. The launcher,
running outside the sandbox, serves requests in order with the trial's real bench command and
writes back what it printed. Standard library only, so the client starts fast inside any sandbox.

  python eval/bench_relay.py <trial folder> look          # client: what ./bench runs
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

WAIT_S = 1800.0      # longest a single bench command may take
POLL_S = 0.05


def client(folder, argv):
    relay = Path(folder) / "relay"
    relay.mkdir(exist_ok=True)
    name = f"{time.time_ns()}-{uuid.uuid4().hex[:6]}"
    tmp = relay / f"{name}.tmp"
    tmp.write_text(json.dumps(dict(argv=argv)))
    tmp.rename(relay / f"{name}.req.json")
    done = relay / f"{name}.done.json"
    deadline = time.time() + WAIT_S
    while not done.exists():
        if time.time() > deadline:
            print("The bench did not answer: the trial launcher may have stopped.", file=sys.stderr)
            return 3
        time.sleep(POLL_S)
    out = json.loads(done.read_text())
    sys.stdout.write(out["stdout"])
    sys.stderr.write(out["stderr"])
    return out["code"]


class Server:
    """Serves one trial's requests in arrival order with the real bench command, in a thread."""

    def __init__(self, folder, bench_command):
        self.relay = Path(folder) / "relay"
        self.relay.mkdir(exist_ok=True)
        self.command = [str(bench_command)]
        self.stop = threading.Event()
        self.served = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=5)

    def _loop(self):
        while not self.stop.is_set():
            requests = sorted(self.relay.glob("*.req.json"))
            if not requests:
                time.sleep(POLL_S)
                continue
            for request in requests:
                self._serve(request)

    def _serve(self, request):
        name = request.name.removesuffix(".req.json")
        try:
            argv = json.loads(request.read_text())["argv"]
            env = {k: v for k, v in os.environ.items() if k != "BENCH_GRADER"}
            done = subprocess.run(self.command + list(argv), capture_output=True, text=True, env=env, timeout=WAIT_S)
            out = dict(stdout=done.stdout, stderr=done.stderr, code=done.returncode)
        except Exception as error:  # noqa: BLE001 - the agent gets the error, the trial goes on
            out = dict(stdout="", stderr=f"bench relay: {type(error).__name__}: {error}\n", code=2)
        request.unlink(missing_ok=True)
        tmp = self.relay / f"{name}.out.tmp"
        tmp.write_text(json.dumps(out))
        tmp.rename(self.relay / f"{name}.done.json")
        self.served += 1


if __name__ == "__main__":
    sys.exit(client(sys.argv[1], sys.argv[2:]))
