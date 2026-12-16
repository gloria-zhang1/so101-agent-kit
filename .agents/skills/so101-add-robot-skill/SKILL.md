---
name: so101-add-robot-skill
description: Add or improve a robot skill (grasp, pinch, carry, push, ...) in the so101-agent-kit harness, following the builder contract and passing the generality gate in the twin. Use when the person asks for a new arm capability or a fix to how a skill behaves.
---

# Add or improve a robot skill

A robot skill is Python that the run-time model calls through `./so101 run --calls`. It is a contract: inputs, preconditions, a postcondition, how the postcondition is checked, and failure reasons the model can act on. Read the builder contract in `AGENTS.md` first. Its rules decide what belongs in a skill.

## Decide whether a skill is the right fix

- If a run failed because the model planned badly, the fix is better information or more options for the model (a clearer reason code, a reachability query, a measurement), not a skill that does the planning for it.
- **Extend before you add.** If an existing skill almost does it, give it a parameter.
- Never put in a skill: a particular object's name, size or colour; a side (`left_…`/`right_…`); coordinates or joint angles copied from a past run; a fixed sequence such as "nudge, then grasp, then carry".

## Where skills live

- The bench skills are methods of `Bench` in `harness/real_bench.py`, listed in `Bench.SKILLS`. Each takes a `call` dict with `hand` and returns `success(...)` or `failure(code, sentence, ...)`. The sentence says what happened and what to try next.
- The motion underneath is in `motion/` (`real_arm.py` for one arm, `body.py` and `clearance.py` for keeping the arms apart). Contact is felt through the joints, not guessed.
- The skill's docstring is what `./so101 skills` shows the run-time model. Add a row to the skill tables in `docs/OPERATING.md` too.
- Shared shapes and reason codes are in `harness/contracts.py`. Use them.

## The generality gate (required)

Write tests in `tests/test_real_twin.py` (or a new `tests/test_<skill>.py`) that run the skill on the twin:

- **with each hand**, and
- **on at least two different objects** (scene files: `eval/real_scenes/desk.json` and `tests/scenes/` show the format; place things well inside both hands' reach and clearances: the twin's physics is sensitive near limits),
- checking the **postcondition from the twin's true poses** (`truth`), not from the skill's own claim,
- and at least one **failure case** that returns the right reason code with nothing claimed.

Then run the whole suite: `.venv/bin/python -m pytest`.

## Real arms

A new skill's first contact on real arms is supervised by the person who owns them. Say so in the skill's docs and in the tables (mark it "twin only so far"). Don't change safety values in `motion/real_arm.py` (marked `SAFETY VALUE`) without the owner's approval.
