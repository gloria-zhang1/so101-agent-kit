---
name: so101-compare-models
description: Compare run-time models (through Codex or Claude Code) on the same SO-101 tasks in the twin, with recorded, graded trials and a report. Use when the person wants to benchmark models, or measure whether a change to the harness helped.
---

# Compare models on the twin

`eval/agent_trial.py` starts a command-line agent with the model you name, gives it a task and the operating guide, waits, and grades the result from the twin's true poses. Every trial is a folder in `runs/trials/`: the prompt, the agent's transcript, every bench command and what came back, and the grades.

```sh
PY=.venv/bin/python
# One trial: step 1 of the tidy-table ladder, random table 0, in the twin
$PY -m eval.agent_trial run --agent claude --model <model> --tools skills --step 1 --seed 0 --twin --minutes 15
$PY -m eval.agent_trial run --agent codex  --model <model> --tools skills --step 1 --seed 0 --twin --minutes 15
# A grid, a few at a time
$PY -m eval.agent_trial batch --models <model-a> <model-b> --steps 1 2 --seeds 0 1 2 --jobs 2
# Every finished trial, grouped
$PY -m eval.agent_trial report
```

- **Ask before starting.** Each trial runs a real agent session on the person's own account, for up to `--minutes`. Say how many trials and the time limit, and get their OK.
- `--tools` sets how much help the model gets: `skills` (the full skill set), `cartesian` (fingertip moves and contact only), `raw` (joints and cameras), `code` (a Python interface; it writes its own tools). The guides are `docs/OPERATING.md` and `docs/REAL_ARM_*.md`.
- The ladder's steps (`eval/tidy_table.json`) get harder one way at a time. Same step, same seeds: that is a fair comparison.
- Report the **stage ladder** (see and choose, approach, contact, object moved, grasp and carry, placed, placed under the strict check), not only success. Keep three verdicts apart: the model's own claim, the automatic grade, and the person's grade.
- Gemini CLI isn't wired into the launcher yet. Adding it means one more agent command in `eval/agent_trial.py`, with a test in `tests/test_agent_trial.py`.
