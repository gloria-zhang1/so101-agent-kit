"""Run one tidy-table trial end to end with no one copying prompts: start the run-time model's own
command-line agent (Codex or Claude Code, with the model you name) on the bench, wait for it, then grade.

  PY=.venv/bin/python
  $PY -m eval.agent_trial run --agent codex --model gpt-6.3-astra --tools skills --step 1 --seed 0 --twin
  $PY -m eval.agent_trial run --agent claude --model claude-fable-5-2 --tools skills --step 1 \\
      --task "Put the lipstick into the white box."            # real arms: the person sets the table
  $PY -m eval.agent_trial grade <trial id> --success yes --stage placed --note "..."   # the person's verdict
  $PY -m eval.agent_trial report                              # every trial, grouped
  $PY -m eval.agent_trial schedule                            # the real eval set: done so far, and what is next
  $PY -m eval.agent_trial run --agent codex --model gpt-6.3-astra --eval-task t1 --setup A   # one eval-set trial

Each trial is a folder in runs/trials/: trial.json (what ran and every grade), prompt.md, the
agent's own transcript (agent.jsonl) and final message (final.md), events.jsonl (every bench
command it ran and what came back), the bench's run folders, and before/after pictures.

Three verdicts are kept apart: the model's own claim (the JSON line it ends with), the automatic
grade (twin: true poses; real: an independent vision judge comparing the before and after tower
pictures), and the person's grade, which overrides both in the report.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import sys
import time
from pathlib import Path

from eval import bench_relay

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "runs" / "trials"
EVAL_SET = ROOT / "eval" / "real_eval_v1.json"
# The Python that runs the bench. One environment with LeRobot (real arms) and MuJoCo (twin) is
# simplest; when they live in two, set SO101_TWIN_PYTHON and SO101_REAL_PYTHON.
PY_TWIN = Path(os.environ.get("SO101_TWIN_PYTHON") or sys.executable)
PY_REAL = Path(os.environ.get("SO101_REAL_PYTHON") or sys.executable)
CODEX = os.environ.get("SO101_CODEX") or shutil.which("codex") or "codex"
CLAUDE = os.environ.get("SO101_CLAUDE") or shutil.which("claude") or "claude"
DOCS = {"raw": "docs/REAL_ARM_RAW.md", "cartesian": "docs/REAL_ARM_CARTESIAN.md", "skills": "docs/OPERATING.md",
        "code": "docs/REAL_ARM_CODE.md"}
STAGES = json.loads((ROOT / "eval" / "tidy_table.json").read_text())["stages"]
JUDGE_MODEL = "claude-opus-5-5"


# -- the trial folder -----------------------------------------------------------------------

def _short(model):
    return re.sub(r"[^a-z0-9.]+", "", model.lower().replace("claude-", "").replace("gpt-", ""))[:16]


def harness_version():
    """The git commit plus a fingerprint of uncommitted changes to the code and docs the model uses,
    so trials from different harness versions are never pooled by accident."""
    import hashlib
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    # eval/video.py is left out: it draws the video after the trial and never reaches the model.
    diff = subprocess.run(["git", "diff", "HEAD", "--", "harness", "motion", "perception", "eval", "docs", "sim_assets",
                           ":(exclude)eval/video.py"], cwd=ROOT, capture_output=True, text=True).stdout
    new = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "harness", "motion", "perception", "eval",
                          "docs", "sim_assets"], cwd=ROOT, capture_output=True, text=True).stdout
    for name in sorted(new.split()):
        diff += name + (ROOT / name).read_text(errors="replace")
    return head + ("+" + hashlib.sha1(diff.encode()).hexdigest()[:8] if diff else "")


def create(*, agent, model, tools, step, station, task=None, seed=None, scene=None, minutes=20, note="", max_calls=None,
           record=None, prepared=None):
    """Make the trial folder: trial.json, the scene (twin), the bench command and the prompt."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    task_tag = ""
    if prepared is not None and prepared[1].get("eval_task"):
        t = prepared[1]
        task_tag = f"-{t['eval_task']}{t.get('setup', '')}" + ("-plus" if t.get("level") == 2 else "")
    base_id = f"{stamp}-{station}-{_short(model)}-{tools}-s{step}" + task_tag + (f"-seed{seed}" if seed is not None else "")
    for n in range(100):                             # trials started in the same second stay apart
        trial_id = base_id if n == 0 else f"{base_id}.{n}"
        folder = TRIALS / trial_id
        try:
            folder.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    info = dict(id=trial_id, created=stamp, agent=agent, model=model, tools=tools, step=step, station=station,
                seed=seed, minutes=minutes, note=note, status="created", harness=harness_version(), max_calls=max_calls,
                record=(station == "real") if record is None else bool(record))
    if station == "twin":
        if prepared is not None:                     # a twin table built elsewhere (eval.twin_eval)
            scene_dict, task_dict = prepared
            scene_path = folder / "scene.json"
            scene_path.write_text(json.dumps(scene_dict, indent=1))
            info["task"] = task_dict
        elif scene:
            scene_path = Path(scene).resolve()
            info["task"] = dict(instruction=task, targets={}, others=[])
        else:
            from eval.real_tasks import twin_scene
            scene_dict, task_dict = twin_scene(step, seed or 0)
            scene_path = folder / "scene.json"
            scene_path.write_text(json.dumps(scene_dict, indent=1))
            info["task"] = task_dict if not task else {**task_dict, "instruction": task}
        info["scene"] = str(scene_path)
        python, extra = PY_TWIN, f'--twin --scene "{scene_path}" --twin-state "{folder / "twin"}" '
    else:
        if not task:
            raise SystemExit("A real trial needs --task: the instruction, naming the objects on the table.")
        info["task"] = dict(instruction=task)
        python, extra = PY_REAL, ""
    direct = folder / "bench-direct"
    recording = (f'BENCH_LIVE_DIR="{folder / "live"}" BENCH_TELEMETRY="{folder / "telemetry.jsonl"}" '
                 if info["record"] else "")
    direct.write_text("#!/bin/sh\n# The bench for this trial (tool level and station fixed). Run by the launcher.\n"
                      f'cd "{ROOT}" && {recording}BENCH_TRIAL="{folder}" exec "{python}" -m harness.real_bench {extra}"$@"\n')
    direct.chmod(0o755)
    relay = folder / "bench"
    client = PY_TWIN if PY_TWIN.exists() else Path(sys.executable)
    relay.write_text("#!/bin/sh\n# The model's bench: hands each command to the launcher, outside any sandbox.\n"
                     f'exec "{client}" "{ROOT / "eval" / "bench_relay.py"}" "{folder}" "$@"\n')
    relay.chmod(0o755)
    info["bench"] = str(direct)
    if tools == "code":                              # the model's interface at the code level (harness/arm_server.py)
        if station != "twin":
            raise SystemExit("The code level runs on the twin only: it has not had a supervised first use on real arms.")
        shutil.copy(ROOT / "harness" / "so101_client.py", folder / "so101.py")
    (folder / "trial.json").write_text(json.dumps(info, indent=1))
    (folder / "prompt.md").write_text(prompt(info))
    return folder


def prompt(info):
    twin = info["station"] == "twin"
    doc = ROOT / DOCS[info["tools"]]
    where = ("the twin of an SO-101 station: a physics copy with two arms and the station's cameras"
             if twin else "a real SO-101 station: two arms and its cameras")
    budget = (f" Skill-call budget: {info['max_calls']} calls in all (the bench refuses calls past it)."
              if info.get("max_calls") else "")
    return f"""You are the run-time model driving {where}.

Task: {info["task"]["instruction"]}

This is an evaluation trial ({info["id"]}). You decide everything: what you see, which hand, which
skills, in what order, and what to do when something fails.

{_how_to_act(info)}
- Read the instructions first: {doc}
- Look at the pictures each command saves (open the .jpg files): they are how you see the table.
- You are not the builder. Do not edit, create or delete any file in the repository, and ignore
  AGENTS.md (it is for the people who build the harness). There is no rehearsal twin in this trial.
- Every command is approved for this trial. The person who started it is {"not involved" if twin else "nearby for safety only"}:
  never ask them anything or wait for them.
  Work until the task is done or you are sure it cannot be done. Time limit: {info["minutes"]} minutes.{budget}
- When you finish, fold the arms ({"`so101.fold(hand)`" if info["tools"] == "code" else "`./bench fold`"}). Then end your final message with exactly
  one line of JSON, your own claim (a separate grader checks the table):
  {{"claim": "done" | "partial" | "gave_up", "furthest_stage": "<one of: {', '.join(STAGES[:6])}>", "note": "<what worked, what failed and why, which tool you wished you had>"}}
"""


def _how_to_act(info):
    if info["tools"] == "code":
        return """- Your only way to act and to see is the Python module `so101.py` in your working directory: write
  your own scripts and tools in this folder (`import so101`) and run them with `python3`. There are no
  skills and no `./bench` at this tool level ("code"): you build what you need."""
    return f"""- Your only way to act and to see is the command `./bench` in your working directory. It takes the
  same subcommands as `./so101` in the instructions, for example `./bench look`,
  `./bench where --px U V --height-mm H`, `./bench run --calls '[...]'`. Run it directly (no `cd`,
  no pipes). `./bench skills` lists what you can call: this trial is at tool level
  "{info["tools"]}", so some skills in the instructions may not exist here."""


@contextmanager
def code_server(folder, info):
    """At the code level: the arm server holds the twin for the agent's whole run, then saves it and stops."""
    if info["tools"] != "code":
        yield None
        return
    inbox = folder / "code"
    inbox.mkdir(exist_ok=True)
    for name in ("ready", "stop", "stopped"):
        (inbox / name).unlink(missing_ok=True)
    log = open(folder / "arm_server.log", "w")
    proc = subprocess.Popen([str(PY_TWIN), "-m", "harness.arm_server", str(folder)], cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT)
    deadline = time.time() + 180
    while not (inbox / "ready").exists():
        if proc.poll() is not None or time.time() > deadline:
            log.close()
            raise RuntimeError(f"The arm server did not start: {(folder / 'arm_server.log').read_text()[-500:]}")
        time.sleep(0.1)
    try:
        yield proc
    finally:
        (inbox / "stop").write_text("stop")
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=30)
        log.close()


def load(trial_id):
    folder = Path(trial_id) if Path(trial_id).is_absolute() else TRIALS / trial_id
    return folder, json.loads((folder / "trial.json").read_text())


def save(folder, info):
    (folder / "trial.json").write_text(json.dumps(info, indent=1))


# -- bench calls made by the launcher (graders, not the model) --------------------------------

def bench(info, *argv, grader=True, timeout=300):
    env = {**os.environ, "BENCH_TRIAL": str(Path(info["bench"]).parent)}
    if grader:
        env["BENCH_GRADER"] = "1"
    done = subprocess.run([info["bench"], *argv], env=env, capture_output=True, text=True, timeout=timeout)
    return done.stdout, done.stderr


def _json_tail(text):
    """The last top-level JSON object in text (bench commands print logs before their result)."""
    for start in [m.start() for m in re.finditer(r"^\{", text, re.M)][::-1]:
        try:
            return json.loads(text[start:])
        except json.JSONDecodeError:
            continue
    return None


def snapshot(folder, info, name):
    """Tower and wrist pictures (via look) and, in the twin, the true poses."""
    out, err = bench(info, "look")
    shot = _json_tail(out) or {}
    files = shot.get("files", {})
    saved = {}
    for cam, path in files.items():
        if Path(path).exists():
            target = folder / f"{name}-{cam}.jpg"
            shutil.copy(path, target)
            saved[cam] = str(target)
    result = dict(pictures=saved)
    if info["station"] == "twin":
        truth_out, _ = bench(info, "truth")
        result["truth"] = _json_tail(truth_out)
        (folder / f"{name}-truth.json").write_text(json.dumps(result["truth"], indent=1))
    if not saved:
        result["error"] = (err or out)[-500:]
    return result


# -- the agents ---------------------------------------------------------------------------------

def agent_command(info, folder, text, sandbox):
    if info["agent"] == "codex":
        # The sandbox lets it write only in the trial folder, plus the real arms' state folder.
        from motion.real_arm import state_dir
        extra = [] if info["station"] == "twin" else ["--add-dir", str(state_dir())]
        # approval_policy never: nobody is there to approve, so commands run or fail inside the sandbox.
        return [CODEX, "exec", "-m", info["model"], "-C", str(folder), "--skip-git-repo-check", "--json",
                "-o", str(folder / "final.md"), "-s", sandbox, "-c", 'approval_policy="never"', *extra, text]
    if info["agent"] == "claude":
        tools = (["Bash(python3:*)", "Write", "Edit"] if info["tools"] == "code" else ["Bash(./bench:*)"])
        return [CLAUDE, "-p", text, "--model", info["model"], "--output-format", "stream-json", "--verbose",
                "--permission-mode", "dontAsk", "--allowedTools", *tools, "Read", "Glob"]
    raise ValueError(f"Unknown agent {info['agent']!r}.")


def run_script(folder, info):
    """The "script" agent, for tests of this launcher: runs bench argument lists from info["script"]
    in order, then claims what the script says. No model is involved."""
    started = time.time()
    with bench_relay.Server(folder, info["bench"]):
        for argv in info["script"].get("commands", []):
            subprocess.run([str(folder / "bench"), *argv], cwd=folder, capture_output=True, timeout=600)
        for code in info["script"].get("python", []):  # the code level: Python run in the trial folder
            done = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True, timeout=600)
            with open(folder / "script.log", "a") as f:
                f.write(done.stdout + done.stderr)
    (folder / "final.md").write_text(json.dumps(info["script"].get("claim", {})) + "\n")
    return "finished", round(time.time() - started, 1)


def _timestamp_events(stream, raw, timed_path):
    """Copy the agent's JSON event stream to agent.jsonl as it comes, and to agent-timed.jsonl with the
    time each line arrived, so the trial video shows what the model said when it said it."""
    with open(timed_path, "w") as timed:
        for line in stream:
            raw.write(line)
            raw.flush()
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            timed.write(json.dumps(dict(t=round(time.time(), 3), event=event)) + "\n")
            timed.flush()


def start_recording(folder, info):
    """Real trials: the recorder owns the three cameras for the whole trial (eval.recorder)."""
    if not info.get("record"):
        return None
    from eval import recorder
    proc = subprocess.Popen([str(PY_REAL), "-m", "eval.recorder", str(folder)], cwd=ROOT,
                            stdout=open(folder / "recorder.log", "w"), stderr=subprocess.STDOUT)
    if not recorder.wait_until_live(folder, tuple(recorder.station_cameras()), timeout_s=20):
        missing = sorted(p.stem for p in (folder / "video").glob("*.missing"))
        print(f"recorder: no live picture yet from {', '.join(missing) or 'some cameras'}; it keeps trying, and "
              "the bench takes those pictures directly meanwhile", flush=True)
    return proc


def stop_recording(folder, proc):
    if proc is None:
        return
    from eval import recorder
    recorder.stop(folder)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.terminate()


def make_video(folder):
    """The shareable trial video (eval.video); a failure here never fails the trial."""
    try:
        from eval import video
        return str(video.compose(folder))
    except Exception as error:  # noqa: BLE001
        return f"no video: {type(error).__name__}: {error}"


def run_agent(folder, info, sandbox="workspace-write"):
    if info["agent"] == "script":
        return run_script(folder, info)
    text = (folder / "prompt.md").read_text()
    command = agent_command(info, folder, text, sandbox)
    started = time.time()
    with open(folder / "agent.jsonl", "w") as out, open(folder / "agent.stderr", "w") as err:
        with bench_relay.Server(folder, info["bench"]):
            proc = subprocess.Popen(command, cwd=folder, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                    start_new_session=True, text=True)
            reader = threading.Thread(target=_timestamp_events, args=(proc.stdout, out, folder / "agent-timed.jsonl"),
                                      daemon=True)
            reader.start()
            try:
                proc.wait(timeout=info["minutes"] * 60)
                status = "finished" if proc.returncode == 0 else f"agent exited {proc.returncode}"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                status = "timed out"
            reader.join(timeout=30)                    # the event log is complete before anyone reads it
    if info["agent"] == "claude":
        final = ""
        for line in (folder / "agent.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "result":
                final = event.get("result") or ""
                info["cost_usd"] = event.get("total_cost_usd")
        (folder / "final.md").write_text(final)
    return status, round(time.time() - started, 1)


PRICES = ROOT / "eval" / "prices.json"


def usage(folder, info):
    """Tokens the agent used, from its own log (Codex: turn.completed events), and their cost in dollars
    when eval/prices.json has the model's price. Claude runs already report total_cost_usd."""
    tokens = {}
    path = folder / "agent.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "turn.completed":
                for key, value in (event.get("usage") or {}).items():
                    if isinstance(value, (int, float)):
                        tokens[key] = tokens.get(key, 0) + value
    out = dict(tokens=tokens or None)
    price = json.loads(PRICES.read_text()).get("models", {}).get(info["model"]) if PRICES.exists() else None
    if tokens and price and info.get("cost_usd") is None:
        cached = tokens.get("cached_input_tokens", 0)
        dollars = ((tokens.get("input_tokens", 0) - cached) * price["input_per_mtok"]
                   + cached * price.get("cached_input_per_mtok", price["input_per_mtok"])
                   + tokens.get("output_tokens", 0) * price["output_per_mtok"]) / 1e6
        out["cost_usd"] = round(dollars, 4)
    return out


def claim(final_text):
    for line in reversed((final_text or "").strip().splitlines()):
        line = line.strip().strip("`")
        if line.startswith("{") and "claim" in line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return dict(unparsed=line)
    return None


def tally(folder):
    """What the model did, from the bench's own log: commands, batches, calls, failures by code."""
    events = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()] if (folder / "events.jsonl").exists() else []
    failures, stages, statuses = {}, {}, {}
    calls = 0
    for event in events:
        for result in event.get("results", []):
            calls += 1
            if result.get("status"):
                statuses[result["status"]] = statuses.get(result["status"], 0) + 1
            if result.get("ok") is False:
                code = (result.get("reason") or "error").split(":")[0]
                failures[code] = failures.get(code, 0) + 1
                stage = f"{result.get('skill')}/{result.get('failed_stage') or '?'}"
                stages[stage] = stages.get(stage, 0) + 1
    commands = {}
    for event in events:
        commands[event["command"]] = commands.get(event["command"], 0) + 1
    return dict(commands=commands, skill_calls=calls, failures=failures, failed_stages=stages, statuses=statuses,
                bench_seconds=round(sum(e.get("s", 0) for e in events), 1))


def judge(folder, info, before, after):
    """Real trials: an independent vision model compares the before and after tower pictures."""
    b, a = before["pictures"].get("tower"), after["pictures"].get("tower")
    if not (b and a):
        return dict(grader="judge", error="missing tower pictures")
    question = f"""Two pictures from a camera above a table, before and after a robot tried this task:
"{info["task"]["instruction"]}"
Before: {b}
After: {a}
Open both pictures. Judge only from them. Reply with one line of JSON:
{{"success": true|false, "stage": "<one of: {', '.join(STAGES)}>", "evidence": "<what you see>"}}"""
    done = subprocess.run([CLAUDE, "-p", question, "--model", JUDGE_MODEL, "--permission-mode", "dontAsk",
                           "--allowedTools", "Read"], cwd=folder, capture_output=True, text=True, timeout=600)
    verdict = claim(done.stdout.replace('"success"', '"claim_success"')) or {}
    verdict = {("success" if k == "claim_success" else k): v for k, v in verdict.items()}
    return dict(grader=f"judge {JUDGE_MODEL}", **verdict)


def eval_set(path=None):
    return json.loads(Path(path or EVAL_SET).read_text())


def eval_slots(spec):
    """Every trial the eval set asks for, in running order: each sitting runs every task once per setup."""
    slots, done = [], {}
    for sitting in range(1, spec["sittings"] + 1):
        for setup in sorted({s for t in spec["tasks"] for s in t["setups"]}):
            for task in spec["tasks"]:
                if setup not in task["setups"]:
                    continue
                done[(task["id"], setup)] = done.get((task["id"], setup), 0) + 1
                slots.append(dict(sitting=sitting, task=task["id"], setup=setup, round=done[(task["id"], setup)],
                                  step=task["step"], instruction=task["instruction"], placing=task["setups"][setup],
                                  needs=task.get("needs")))
    return slots


def _eval_trials(spec):
    """Counted trials of this eval set, by (task, setup), oldest first."""
    found = {}
    if not TRIALS.exists():
        return found
    for path in sorted(TRIALS.glob("*/trial.json")):
        info = json.loads(path.read_text())
        tag = info.get("eval") or {}
        if tag.get("set") != spec["name"] or info.get("status") in ("created", "running") or not info.get("counted", True):
            continue
        found.setdefault((tag["task"], tag["setup"]), []).append(info)
    return found


def schedule(args):
    """The eval set's trials in running order, which are done (with the verdict and stage reached), and the
    next one: how to set the table and the command to run."""
    spec = eval_set(args.set)
    found = _eval_trials(spec)
    used, rows, upcoming = {}, [], None
    for slot in eval_slots(spec):
        key = (slot["task"], slot["setup"])
        k = used.get(key, 0)
        used[key] = k + 1
        trial = found.get(key, [])[k] if k < len(found.get(key, [])) else None
        if trial:
            ok, stage, source = verdict(trial)
            state = f"{trial['id']}: " + ("not graded" if ok is None else f"{'success' if ok else 'failed'}, {stage or '?'} ({source})")
        else:
            state = "to run"
            upcoming = upcoming or slot
        rows.append(f"| {slot['sitting']} | {slot['task']} | {slot['setup']} | {slot['instruction']} | {state} |")
    lines = [f"{spec['name']}: {sum(len(v) for v in found.values())} of {len(rows)} trials run.", "",
             "| sitting | task | setup | instruction | result |", "| --- | --- | --- | --- | --- |", *rows]
    if upcoming:
        lines += ["", f"Next: {upcoming['task']} setup {upcoming['setup']} (sitting {upcoming['sitting']}).",
                  f"Set the table: {upcoming['placing']}"]
        if upcoming.get("needs"):
            lines.append(f"Needs: {upcoming['needs']}.")
        lines.append(f"Run: .venv/bin/python -m eval.agent_trial run --agent {spec['agent']} --model {spec['model']} "
                     f"--eval-task {upcoming['task']} --setup {upcoming['setup']}")
    text = "\n".join(lines)
    print(text)
    return dict(slots=len(rows), next=upcoming)


def _from_eval_set(args):
    """--eval-task: the step, instruction, tool level and time limit come from the eval set."""
    spec = eval_set(args.set)
    task = next((t for t in spec["tasks"] if t["id"] == args.eval_task), None)
    if task is None:
        raise SystemExit(f"No task {args.eval_task!r} in {spec['name']}: {[t['id'] for t in spec['tasks']]}")
    if args.setup not in task["setups"]:
        raise SystemExit(f"Task {task['id']} has setups {sorted(task['setups'])}; give --setup.")
    args.step, args.task = task["step"], task["instruction"]
    if args.twin:                                    # the same task on the twin (eval.twin_eval), graded from truth
        from eval import twin_eval
        seed, level = args.seed or 0, int(getattr(args, "level", 1) or 1)
        name = twin_eval.EVAL_SET_NAME if level == 1 else twin_eval.PLUS_SET_NAME
        args.prepared = twin_eval.scene(task["id"], args.setup, seed, level=level)
        args.task = None
        args.tools = spec.get("tools", args.tools)
        args.minutes = spec.get("minutes", args.minutes)
        args.note = " ".join(x for x in (f"{name} {task['id']}{args.setup} seed {seed}", args.note or "") if x)
        return dict(set=name, task=task["id"], setup=args.setup, seed=seed, level=level)
    args.tools = spec.get("tools", args.tools)
    args.minutes = spec.get("minutes", args.minutes)
    args.note = " ".join(x for x in (f"{spec['name']} {task['id']}{args.setup}: {task['setups'][args.setup]}",
                                     args.note or "") if x)
    return dict(set=spec["name"], task=task["id"], setup=args.setup)


def _from_rc(args):
    """--rc-task: a RoboDojo-RC Tier 1 task sized for the SO-101, on the twin (eval.robodojo_twin). Its trials
    are filed as steps 11-16, apart from the eval set's steps 1-5."""
    from eval import robodojo_twin
    if not args.twin:
        raise SystemExit("--rc-task runs on the twin. On the real arms, set the table from docs/ROBODOJO_RC_SO101.md "
                         "and give --task with the instruction.")
    name = robodojo_twin.BY_SHORT.get(args.rc_task, args.rc_task)
    if name not in robodojo_twin.TASKS:
        raise SystemExit(f"No RoboDojo-RC task {args.rc_task!r}: {sorted(robodojo_twin.BY_SHORT)}")
    seed = args.seed or 0
    args.prepared = robodojo_twin.scene(name, seed)
    short = robodojo_twin.TASKS[name]["short"]
    args.step, args.task = 10 + int(short[2:]), None
    args.note = " ".join(x for x in (f"{robodojo_twin.SET_NAME} {name} seed {seed}", args.note or "") if x)
    return dict(set=robodojo_twin.SET_NAME, task=name, seed=seed)


def run(args):
    tag = (_from_rc(args) if getattr(args, "rc_task", None) else
           _from_eval_set(args) if getattr(args, "eval_task", None) else None)
    if args.step is None:
        raise SystemExit("Give --step (or --eval-task).")
    folder = create(agent=args.agent, model=args.model, tools=args.tools, step=args.step,
                    station="twin" if args.twin else "real", task=args.task, seed=args.seed, scene=args.scene,
                    minutes=args.minutes, note=args.note or "", max_calls=args.max_calls,
                    record=False if args.no_record else None, prepared=getattr(args, "prepared", None))
    info = json.loads((folder / "trial.json").read_text())
    if tag:
        info["eval"] = tag
        save(folder, info)
    if args.agent == "script":
        info["script"] = json.loads(Path(args.script).read_text())
        save(folder, info)
    if info["station"] == "twin":
        _fresh(info)
    recorder = start_recording(folder, info)
    info["before"] = snapshot(folder, info, "before")
    info["status"] = "running"
    save(folder, info)
    print(f"trial {info['id']}: {info['agent']} {info['model']} at tool level {info['tools']}, step {info['step']}",
          flush=True)
    with code_server(folder, info):
        status, seconds = run_agent(folder, info, args.sandbox)
    info.update(status=status, agent_seconds=seconds)
    info.update(usage(folder, info))
    info["did"] = tally(folder)
    # A trial counts only if the model got going: it ran the bench, or ran out its time.
    info["counted"] = bool(info["did"]["commands"]) or status in ("finished", "timed out")
    if not info["counted"]:
        info["status"] = "agent did not start: " + _agent_error(folder)
    fold_out, _ = bench(info, "fold")
    info["fold_after"] = fold_out.strip()[-300:]
    info["after"] = snapshot(folder, info, "after")
    stop_recording(folder, recorder)
    info["video"] = make_video(folder)
    info["claim"] = claim((folder / "final.md").read_text() if (folder / "final.md").exists() else "")
    info["did"] = tally(folder)
    if not info["counted"]:
        pass
    elif info["station"] == "twin" and info["task"].get("rc_task"):
        from eval.robodojo_twin import grade as rubric_grade
        info["grade"] = rubric_grade(info["task"], Path(info["bench"]).parent / "twin" / "track.jsonl")
    elif info["station"] == "twin" and info["task"].get("targets"):
        from eval.real_tasks import grade_twin
        info["grade"] = grade_twin(info["task"], info["before"]["truth"], info["after"]["truth"])
    elif args.judge:
        info["grade"] = judge(folder, info, info["before"], info["after"])
    info["person"] = None
    save(folder, info)
    summary = {k: info.get(k) for k in ("id", "status", "counted", "agent_seconds", "claim", "grade", "did",
                                        "tokens", "video")}
    print(json.dumps(summary, indent=1))
    return info


def _agent_error(folder):
    """The agent's own words on why it stopped (last result message, or the end of stderr)."""
    final = (folder / "final.md").read_text().strip() if (folder / "final.md").exists() else ""
    err = (folder / "agent.stderr").read_text().strip() if (folder / "agent.stderr").exists() else ""
    return (final or err or "no output")[-300:]


def _fresh(info):
    """Reset the trial's twin to its scene with the arms folded."""
    folder = Path(info["bench"]).parent
    env = {**os.environ, "BENCH_TRIAL": str(folder), "BENCH_GRADER": "1"}
    subprocess.run([str(PY_TWIN), "-m", "harness.real_bench", "--twin", "--scene", info["scene"], "--twin-state",
                    str(folder / "twin"), "--fresh", "state"], cwd=ROOT, env=env, capture_output=True, timeout=300)


# -- The person's grade and the report --------------------------------------------------------

def grade(args):
    folder, info = load(args.trial)
    if args.stage and args.stage not in STAGES:
        raise SystemExit(f"stage must be one of {STAGES}")
    info["person"] = dict(success=args.success == "yes", stage=args.stage, note=args.note or "",
                          at=time.strftime("%Y-%m-%d %H:%M"))
    save(folder, info)
    print(json.dumps(info["person"]))


def verdict(info):
    """The person's grade if they gave one, else the automatic grade. Trials recorded before the kit
    keep the person's grade under "person"."""
    for source in ("person", "grade"):
        g = info.get(source)
        if g and g.get("success") is not None:
            return bool(g["success"]), g.get("stage"), source
    return None, None, None


def report(args):
    rows = {}
    for path in sorted(TRIALS.glob("*/trial.json")):
        info = json.loads(path.read_text())
        if info.get("status") in ("created", "running") or not info.get("counted", True):
            continue
        key = (info["station"], info["model"], info["tools"], info["step"], info.get("harness", "?"))
        rows.setdefault(key, []).append(info)
    lines = ["| station | model | tools | step | harness | trials | success (graded) | claimed done | mean minutes | mean skill calls | mean tokens in / out (k) | mean $ | top failure |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for (station, model, tools, step, version), trials in sorted(rows.items()):
        verdicts = [verdict(t)[0] for t in trials]
        graded = [v for v in verdicts if v is not None]
        claimed = sum(1 for t in trials if (t.get("claim") or {}).get("claim") == "done")
        minutes = sum(t.get("agent_seconds", 0) for t in trials) / len(trials) / 60
        calls = sum(t.get("did", {}).get("skill_calls", 0) for t in trials) / len(trials)
        failures = {}
        for t in trials:
            for code, n in t.get("did", {}).get("failures", {}).items():
                failures[code] = failures.get(code, 0) + n
        top = max(failures, key=failures.get) if failures else "-"
        used = [t["tokens"] for t in trials if t.get("tokens")]
        tokens = (f"{sum(u.get('input_tokens', 0) for u in used) / len(used) / 1e3:.0f} / "
                  f"{sum(u.get('output_tokens', 0) for u in used) / len(used) / 1e3:.1f}") if used else "-"
        costs = [t["cost_usd"] for t in trials if t.get("cost_usd") is not None]
        cost = f"{sum(costs) / len(costs):.2f}" if costs else "-"
        lines.append(f"| {station} | {model} | {tools} | {step} | {version} | {len(trials)} | {sum(graded)}/{len(graded)} | "
                     f"{claimed}/{len(trials)} | {minutes:.1f} | {calls:.0f} | {tokens} | {cost} | {top} |")
    if EVAL_SET.exists():
        spec = eval_set()
        found = _eval_trials(spec)
        if found:
            want = {t["id"]: sum(1 for s in eval_slots(spec) if s["task"] == t["id"]) for t in spec["tasks"]}
            lines += ["", f"{spec['name']}, by task (stage reached: the person's grade, else the automatic one):", "",
                      "| task | instruction | trials | success | stages reached |", "| --- | --- | --- | --- | --- |"]
            for task in spec["tasks"]:
                trials = [t for (tid, _), ts in found.items() if tid == task["id"] for t in ts]
                verdicts = [verdict(t) for t in trials]
                graded = [v[0] for v in verdicts if v[0] is not None]
                stages = ", ".join(v[1] or "?" for v in verdicts) or "-"
                lines.append(f"| {task['id']} | {task['instruction']} | {len(trials)}/{want[task['id']]} | "
                             f"{sum(graded)}/{len(graded)} | {stages} |")
    text = "\n".join(lines)
    (TRIALS / "report.md").parent.mkdir(parents=True, exist_ok=True)
    (TRIALS / "report.md").write_text(text + "\n")
    print(text)


def batch(args):
    """Twin only: every combination of model, tool level, step and seed, a few at a time, each in its
    own process and its own twin. Prints one line per finished trial, then the report."""
    from concurrent.futures import ThreadPoolExecutor
    if args.rc:                                      # RoboDojo-RC Tier 1, SO-101 sizes, on the twin
        from eval import robodojo_twin
        grid = [(model, tools, ("rc", spec["short"]), seed) for spec in robodojo_twin.TASKS.values()
                for seed in args.seeds for tools in args.tools for model in args.models]
    elif args.eval_set:                              # the eval set's tasks and setups on the twin
        tasks = [t["id"] for t in eval_set()["tasks"]]
        grid = [(model, tools, (task, setup), seed) for task in tasks for setup in ("A", "B") for seed in args.seeds
                for tools in args.tools for model in args.models]
    else:
        grid = [(model, tools, step, seed) for step in args.steps for seed in args.seeds
                for tools in args.tools for model in args.models]

    def one(cell):
        model, tools, step, seed = cell
        agent = args.agent or ("claude" if model.startswith("claude") else "codex")
        where = (["--rc-task", step[1]] if isinstance(step, tuple) and step[0] == "rc" else
                 ["--eval-task", step[0], "--setup", step[1], "--level", str(args.level)] if isinstance(step, tuple)
                 else ["--step", str(step)])
        command = [sys.executable, "-m", "eval.agent_trial", "run", "--agent", agent, "--model", model,
                   "--tools", tools, *where, "--seed", str(seed), "--twin", "--minutes", str(args.minutes),
                   "--note", args.note or "batch"]
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        out = _json_tail(done.stdout) or {}
        grade = out.get("grade") or {}
        line = (f"{model} {tools} {step} seed {seed}: {out.get('status', 'launcher failed')}, "
                f"graded {grade.get('stage', '-')}, claimed {(out.get('claim') or {}).get('claim', '-')}, "
                f"{out.get('agent_seconds', 0):.0f} s  [{out.get('id', done.stderr[-200:])}]")
        print(line, flush=True)
        return out

    print(f"{len(grid)} trials, {args.jobs} at a time.", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(one, grid))
    report(args)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="one trial: start the agent, wait, grade")
    p.add_argument("--agent", choices=("codex", "claude", "script"), required=True,
                   help="script: no model, runs --script (a JSON file of bench argument lists), for tests")
    p.add_argument("--script", help="script agent: {commands: [[bench args...], ...], claim: {...}}")
    p.add_argument("--model", required=True, help="e.g. gpt-6.3-astra, gpt-6.2-astra, claude-fable-5-2")
    p.add_argument("--tools", choices=tuple(DOCS), default="skills")
    p.add_argument("--step", type=int, choices=range(1, 6), help="required unless --eval-task")
    p.add_argument("--eval-task", help="a task of the real eval set (e.g. t1): step and instruction come from it")
    p.add_argument("--setup", help="with --eval-task: which table setup (A or B)")
    p.add_argument("--set", help="eval set file (default eval/real_eval_v1.json)")
    p.add_argument("--level", type=int, default=1, choices=(1, 2), help="twin eval set: 2 = the step-up tables")
    p.add_argument("--rc-task", help="twin: a RoboDojo-RC Tier 1 task sized for the SO-101 (rc1..rc6 or its name; "
                                     "eval/robodojo_twin.py), graded by its rubric from the twin's trial record")
    p.add_argument("--twin", action="store_true", help="run on the station twin (default: the real arms)")
    p.add_argument("--seed", type=int, help="twin: which random table for the step")
    p.add_argument("--scene", help="twin: a scene file instead of a random table (give --task too)")
    p.add_argument("--task", help="the instruction (required on the real arms; overrides the twin's)")
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--max-calls", type=int, help="skill-call budget for the whole trial (the bench refuses past it)")
    p.add_argument("--no-record", action="store_true", help="real: do not record the cameras and joints")
    p.add_argument("--sandbox", default="workspace-write", help="codex sandbox: workspace-write or danger-full-access")
    p.add_argument("--no-judge", dest="judge", action="store_false", help="real: skip the vision judge")
    p.add_argument("--note")
    p = sub.add_parser("grade", help="the person's verdict on a trial")
    p.add_argument("trial")
    p.add_argument("--success", choices=("yes", "no"), required=True)
    p.add_argument("--stage", help=f"one of {STAGES}")
    p.add_argument("--note")
    sub.add_parser("report", help="all finished trials, grouped by station, model, tool level and step")
    p = sub.add_parser("schedule", help="the real eval set: trials done, and the next one to run")
    p.add_argument("--set", help="eval set file (default eval/real_eval_v1.json)")
    p = sub.add_parser("batch", help="twin only: a grid of trials, a few at a time")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--agent", choices=("codex", "claude"), help="default: claude for claude-* models, else codex")
    p.add_argument("--tools", nargs="+", choices=tuple(DOCS), default=["skills"])
    p.add_argument("--steps", nargs="+", type=int, default=[1])
    p.add_argument("--eval-set", action="store_true", help="run the eval set's tasks and setups (A, B) on the twin")
    p.add_argument("--rc", action="store_true", help="run the six RoboDojo-RC Tier 1 tasks (SO-101 sizes) on the twin")
    p.add_argument("--level", type=int, default=1, choices=(1, 2), help="with --eval-set: 2 = the step-up tables")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--jobs", "-j", type=int, default=3)
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--note")
    args = parser.parse_args(argv)
    return dict(run=run, grade=grade, report=report, batch=batch, schedule=schedule)[args.command](args)


if __name__ == "__main__":
    main()
