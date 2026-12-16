"""Run a policy over a task suite and seeds; write results.jsonl and a ladder summary.

    python -m eval.runner --suite core --seeds 0-19 --policy eval.baselines.velocity_scripted -j 8

A policy is a module with run(env) (see eval.env). Short names resolve inside
eval.baselines, so `--policy null` works. Each episode runs in a spawned
process with single-threaded maths libraries, so results do not depend on -j.

Output, in <out>/<stamp>-<policy>/:
- results.jsonl  one line per episode, sorted by task then seed
- summary.json   per task and overall: ladder-reached rates and per-stage True rates
                 with Wilson 95% intervals, score counts, sim time, wall time and calls
- summary.md     the same as a table
- episodes/<task>-<seed>/  a policy's own log of the episode, when it keeps one

In a checkout without the git-ignored runs/ archive (a fresh worktree), pass
--out outside runs/: tests/conftest.py treats any runs/ folder as the archive.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import importlib
import json
import math
import multiprocessing
import os
import statistics
from pathlib import Path
import sys
import time
import traceback


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
STAGE_NUMBERS = range(1, 8)


def single_threaded():
    for name in THREAD_VARS:
        os.environ[name] = "1"


def parse_seeds(text):
    """Non-negative seeds from "0-19", "3", "0,4,7" or "0-4,10-12", sorted."""
    seeds = set()
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = (int(v) for v in part.split("-", 1))
            if high < low:
                raise ValueError(f"Empty seed range {part!r}.")
            seeds.update(range(low, high + 1))
        else:
            seeds.add(int(part))
    if not seeds:
        raise ValueError("No seeds given.")
    return sorted(seeds)


def resolve_policy(name):
    """A policy module by dotted path, or by short name inside eval.baselines."""
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError:
        module = importlib.import_module(f"eval.baselines.{name}")
    if not callable(getattr(module, "run", None)):
        raise ValueError(f"Policy module {module.__name__} has no run(env).")
    return module


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials, as (rate, low, high)."""
    if n == 0:
        return None, None, None
    p = k/n
    denominator = 1 + z*z/n
    centre = (p + z*z/(2*n))/denominator
    half = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/denominator
    return p, max(0., centre - half), min(1., centre + half)


def run_episode(task_name, seed, policy_name, log_root=None, realism="nominal"):
    """One scored episode. Infrastructure failures come back as a result with `infra_error`."""
    from eval.env import EvalEnv
    try:
        policy = resolve_policy(policy_name)
        log_dir = None if log_root is None else Path(log_root)/f"{task_name}-{seed}"
        with EvalEnv(task_name, seed, log_dir=log_dir, realism=realism) as env:
            result = env.run(policy)
        result["policy"] = policy.__name__
        result["infra_error"] = None
        return result
    except Exception as exc:
        return dict(task=task_name, seed=int(seed), policy=policy_name, score=None,
                    infra_error="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def _rate(k, n):
    rate, low, high = wilson(k, n)
    return dict(k=k, n=n, rate=rate, ci95=None if rate is None else [low, high])


def summarize(results):
    """Ladder and stage statistics per task and overall."""
    scored = [r for r in results if r.get("score") is not None]
    groups = {}
    for r in scored:
        groups.setdefault(r["task"], []).append(r)
    if scored:
        groups["overall"] = scored

    def stats(rows):
        reached, true = {}, {}
        for s in STAGE_NUMBERS:
            required = [r for r in rows if s in r["required_stages"]]
            reached[s] = _rate(sum(r["score"] >= s for r in required), len(required))
            applicable = [r for r in rows if r["stages"][str(s)] is not None]
            true[s] = _rate(sum(bool(r["stages"][str(s)]) for r in applicable), len(applicable))
        calls = Counter()
        for r in rows:
            calls.update(r.get("calls", {}))
        sim = [r["sim_time_s"] for r in rows]
        wall = [r["wall_s"] or 0. for r in rows]
        # How long full successes took, so a slow policy shows as a number rather than hiding
        # under a generous budget.
        done = sorted(r["sim_time_s"] for r in rows if r["score"] == 7)
        budgets = sorted({r.get("budget_s") for r in rows if r.get("budget_s") is not None})
        return dict(
            n=len(rows),
            mean_score=round(sum(r["score"] for r in rows)/len(rows), 3),
            score_counts={str(k): sum(r["score"] == k for r in rows) for k in range(0, 8)},
            reached=reached, stage_true=true,
            sim_time_s=dict(mean=round(sum(sim)/len(sim), 2), total=round(sum(sim), 1)),
            time_to_success_s=dict(n=len(done), median=round(statistics.median(done), 1) if done else None,
                                   min=round(done[0], 1) if done else None, max=round(done[-1], 1) if done else None),
            budget_s=budgets,
            wall_s=dict(mean=round(sum(wall)/len(wall), 3), total=round(sum(wall), 1)),
            calls_per_episode={k: round(v/len(rows), 1) for k, v in sorted(calls.items())},
            policy_errors=sum(r.get("error") is not None for r in rows),
        )

    return {name: stats(rows) for name, rows in groups.items()}


def _cell(entry):
    if entry["n"] == 0:
        return "-"
    low, high = entry["ci95"]
    return f"{100*entry['rate']:.0f}% [{100*low:.0f}-{100*high:.0f}]"


def format_summary(summary, header=""):
    from eval.ladder import STAGES
    lines = [header] if header else []
    columns = ["task", "n", "mean score"] + [f"{s} {STAGES[s]}" for s in STAGE_NUMBERS]
    lines += ["Ladder: share of episodes whose score reached each required stage (Wilson 95% CI).", "",
              "| " + " | ".join(columns) + " |", "|" + "---|"*len(columns)]
    for name, stats in summary.items():
        cells = [name, str(stats["n"]), f"{stats['mean_score']:.2f}"] + [_cell(stats["reached"][s]) for s in STAGE_NUMBERS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Stage checks: share of episodes where each applicable stage held, in or out of order.", "",
              "| " + " | ".join(columns[:1] + columns[3:]) + " |", "|" + "---|"*(len(columns) - 2)]
    for name, stats in summary.items():
        lines.append("| " + " | ".join([name] + [_cell(stats["stage_true"][s]) for s in STAGE_NUMBERS]) + " |")
    lines += ["", "| task | score counts 0..7 | full successes | sim s to full success (median, range) | budget s "
                  "| mean sim s | mean wall s | calls per episode | policy errors |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, stats in summary.items():
        counts = " ".join(str(stats["score_counts"][str(k)]) for k in range(8))
        calls = ", ".join(f"{k} {v}" for k, v in stats["calls_per_episode"].items())
        done = stats["time_to_success_s"]
        timing = "-" if not done["n"] else f"{done['median']} ({done['min']}-{done['max']})"
        budget = "/".join(f"{b:g}" for b in stats["budget_s"]) or "-"
        lines.append(f"| {name} | {counts} | {done['n']}/{stats['n']} | {timing} | {budget} | {stats['sim_time_s']['mean']} | "
                     f"{stats['wall_s']['mean']} | {calls} | {stats['policy_errors']} |")
    return "\n".join(lines) + "\n"


def run_suite(tasks, seeds, policy_name, jobs=1, progress=None, log_root=None, realism="nominal"):
    """Every (task, seed) episode, in parallel spawned processes when jobs > 1."""
    single_threaded()
    work = [(task, seed) for task in tasks for seed in seeds]
    results = []
    if jobs <= 1:
        for task, seed in work:
            results.append(run_episode(task, seed, policy_name, log_root, realism))
            if progress:
                progress(results[-1])
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
            futures = [pool.submit(run_episode, task, seed, policy_name, log_root, realism) for task, seed in work]
            for future in as_completed(futures):
                results.append(future.result())
                if progress:
                    progress(results[-1])
    return sorted(results, key=lambda r: (tasks.index(r["task"]), r["seed"]))


def main(argv=None):
    from eval.env import REALISM
    from eval.tasks import SUITES, TASKS
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", default="core", choices=sorted(SUITES))
    parser.add_argument("--tasks", help="comma-separated subset of the suite's tasks")
    parser.add_argument("--seeds", default="0-19")
    parser.add_argument("--policy", default="eval.baselines.velocity_scripted")
    parser.add_argument("-j", "--jobs", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--out", default="runs/eval", help="parent folder for this run's results")
    parser.add_argument("--realism", default="nominal", choices=sorted(REALISM),
                        help="stress: noisier, miscalibrated perception, varied friction and mass, weaker motors")
    args = parser.parse_args(argv)

    tasks = list(SUITES[args.suite])
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        unknown = sorted(set(wanted) - set(TASKS))
        if unknown:
            parser.error(f"unknown tasks {unknown}")
        tasks = [t for t in tasks if t in wanted]
    seeds = parse_seeds(args.seeds)
    policy = resolve_policy(args.policy).__name__

    if Path(args.out).parts[:1] == ("runs",) and not Path("runs").is_dir():
        print("Note: this creates runs/. tests/conftest.py treats any runs/ folder as the local archive, "
              "so archive tests stop skipping here. Pass --out elsewhere in a checkout without the archive.",
              file=sys.stderr)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = "" if args.realism == "nominal" else f"-{args.realism}"
    folder = Path(args.out)/f"{stamp}-{policy.rsplit('.', 1)[-1]}{suffix}"
    folder.mkdir(parents=True, exist_ok=False)
    total = len(tasks)*len(seeds)
    done = [0]

    def progress(result):
        done[0] += 1
        status = "INFRA ERROR" if result.get("infra_error") else f"score {result['score']}"
        print(f"[{done[0]}/{total}] {result['task']} seed {result['seed']}: {status}", file=sys.stderr, flush=True)

    started = time.perf_counter()
    results = run_suite(tasks, seeds, policy, args.jobs, progress, log_root=folder/"episodes", realism=args.realism)
    wall = time.perf_counter() - started
    with open(folder/"results.jsonl", "w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, sort_keys=True) + "\n")
    summary = summarize(results)
    infra = [r for r in results if r.get("infra_error")]
    meta = dict(policy=policy, suite=args.suite, tasks=tasks, seeds=seeds, jobs=args.jobs, episodes=total,
                infra_errors=len(infra), wall_s=round(wall, 1), stamp=stamp, realism=args.realism)
    (folder/"summary.json").write_text(json.dumps(dict(meta=meta, summary=summary), indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    header = (f"# {policy} on {args.suite} ({', '.join(tasks)}), seeds {args.seeds}, realism {args.realism}\n\n"
              f"{total} episodes in {wall:.1f} s wall with -j {args.jobs}; infrastructure errors: {len(infra)}.\n")
    text = format_summary(summary, header)
    (folder/"summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {folder}")
    for result in infra:
        print(f"\n{result['task']} seed {result['seed']}:\n{result['infra_error']}", file=sys.stderr)
    return 1 if infra else 0


if __name__ == "__main__":
    sys.exit(main())
