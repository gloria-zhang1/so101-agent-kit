# Contributing

Thank you for helping. This is a small project, so replies may take a while.

## Before you change code

Read the builder contract in [`AGENTS.md`](AGENTS.md). In short:

- The run-time model makes every decision during a task. Code never does: no object names, no skills named for one side, no scripted sequences of skills, no coordinates or joint angles copied from a past run.
- Nothing about one station goes in code. Ports, camera indices and geometry come from the station folder.
- A robot skill is a contract: inputs, preconditions, a postcondition, how it is checked, and failure reasons the model can act on.
- A skill is usable only after it passes in the twin with each hand and on at least two different objects. Its first contact on real arms is supervised by a person.
- Safety values in `motion/real_arm.py` (marked `SAFETY VALUE`) change only with a clear reason and a maintainer's approval.

If you work with a coding agent, it reads `AGENTS.md` too. The agent skills in `.agents/skills/` (`so101-add-robot-skill`, `so101-diagnose-run`) walk it through the usual jobs.

## Tests

```sh
.venv/bin/python -m pytest -m "not slow"   # about a minute; runs on every push
.venv/bin/python -m pytest                 # everything, about 15 minutes
```

No test opens a camera or a motor, or calls a model. Run the whole suite before a pull request that touches skills, motion or the twin.

## Pull requests

- One change per pull request, with a sentence on why.
- Add a test that fails without your change.
- A new top-level module needs a one-line reason in the description.
- Don't commit your `station/` folder, `runs/`, or anything with people in the pictures.

## Reporting what went wrong on real arms

Open an issue with the command, the output, and the run folder's `log.json` and photos if you can share them. Say which skill, which hand, and what the thing on the table was like.
