# so101-agent-kit: read this first

This kit lets an AI agent drive SO-101 robot arms, or their **twin**: a physics copy that runs the same code with no hardware. You have one of two jobs here. Work out which from what the person asks.

| The person asks you to… | Your job | Before anything else, read |
| --- | --- | --- |
| do something with the arms or the twin ("put the tube in the box", "what's on the table?", "try it in the simulator") | **Operating.** You are the run-time model: you see, decide and act. | [`docs/OPERATING.md`](docs/OPERATING.md), all of it |
| change, fix or extend the kit (a new skill, a bug, support for other hardware) | **Building.** | The builder contract below |
| set up their own arms and cameras | **Setup.** | [`docs/SETUP.md`](docs/SETUP.md) |

If you can't tell which they mean, ask. Keep the jobs apart: while operating, don't edit code; while building, don't run tasks on the real arms unless the person asks.

First time here? Run `./so101 doctor`. It says what is installed, and whether the twin and the real arms are ready. `./so101 hello --twin` then shows the twin's arms dancing and drawing a heart (a quick install check; on the real arms, run `hello` only when the person asks). If the kit isn't installed yet, the README's quick start installs it (one Python environment in `.venv`).

Agent skills for recurring jobs (operating, adding a robot skill, describing a station, comparing models, diagnosing a failed run) are in `.agents/skills/`. Claude Code finds the same skills through `.claude/skills/`.

# Building: the builder contract

These rules are for any agent that changes this repository. They separate two jobs that are easy to blur:

- **The run-time model** is whichever model the user picks to drive the station. It makes decisions *during a run*: which object, which arm, one hand or two, which strategy, when to switch strategy, when to give up and ask.
- **The builder** (you, between runs) builds the harness that model works inside: general skills, perception, world state, motion and IK, safety, memory, tests and evaluation.

The builder never makes a run-time decision in code. If the run-time model cannot express a choice, give it a way to express that choice. Do not make the choice for it.

## Never in code

- Anything about one particular station: serial ports, camera indices, arm placement, lens models, table height. These come from the station folder (`world/station.py`).
- Object names, titles or colours, or coordinates, poses and joint angles copied from a past run. Saved runs are evidence, not a motion program.
- Side-specific skills. A skill takes `hand` (or `hands`) as a parameter. Do not write `left_…` or `right_…` skill functions, and do not add new top-level modules named for one side or one object.
- Task sequences such as "nudge, then grasp, then carry". Sequences are plans the run-time model writes from what it sees.

Fixed safety values are the exception: joint ranges, speed and torque caps, current limits, temperature limits and fault handling belong in code. Change them only with the maintainer's approval.

## Every change

1. **Name the layer** before you write code: perception, world state, skill, motion/IK, safety, memory or eval. New general code goes in a package named for its layer (`perception/`, `world/`, `skills/`, `motion/`, `safety/`, `memory/`, `eval/`). Create the package the first time it is needed.
2. **Skills are contracts.** Each skill declares its inputs, preconditions, postcondition and how the postcondition is checked. It returns success or failure with a reason the run-time model can act on, such as "unreachable for this hand" or "object slipped".
3. **Generality gate.** A skill is usable only after it passes in the twin with each hand the station has and at least two different objects. Its first contact on real arms is supervised by a person at the bench.
4. **One interface for the twin and the real arms.** If a station lacks a capability (one arm, no wrist camera), `capabilities()` must say so. Do not run task trials that cannot succeed with the declared tools.
5. **Extend before you add.** Improve an existing general skill rather than creating a new file. A new top-level module needs a one-line reason in the commit message.

## When a run fails

- Classify the failure: missing capability, faulty skill, perception error, planning error by the run-time model, or safety stop.
- Fix it in the layer where it belongs. A planning error is fixed by giving the model better information or more options (a reachability query, a strategy step, a clearer failure reason), never by scripting the answer.
- Add the case to the evaluation set and re-run the evaluation, not only the unit tests.

## What counts as progress

The stage-ladder score on the evaluation tasks: see and choose, approach, contact, object moves, grasp and carry, placed, placed under the strict check. Report how far each run got. Passing tests, arm movement, or a tool returning `ok` are not task progress. Keep the independent grader's verdict separate from the model's own claim of success.

## Stop and ask the person you're working for when

- calibration or setup needs hands on the hardware,
- a missing capability will take more than a day to build,
- a safety limit, calibration file or motor setting would change,
- you are about to power the arms or make first contact with a new skill.

Ask one clear question with the options and your recommendation.

## Layout and tests

| Path | Layer |
| --- | --- |
| `world/station.py` | The station folder: hardware (`station.toml`) and measured geometry (`calibration.json`) |
| `perception/` | Cameras and lens geometry, locating things, what changed |
| `motion/` | Kinematics, the real-arm driver (`real_arm.py`, through LeRobot), the body model for clearance |
| `skills/`, `world/` | Skill registry and contracts; the self-model (reach, feasibility) |
| `harness/` | The bench the run-time model acts through (`real_bench.py`, run as `./so101`), `doctor.py`, `hello.py` (the setup check), shared shapes (`contracts.py`) |
| `sim_assets/` | The MuJoCo twin, built from the station file |
| `eval/` | Tasks, graders, the trial launcher, session recording (`./so101 record`) and its video |

Run the tests with `.venv/bin/python -m pytest` (about 15 minutes; `-m "not slow"` is quicker). None of them open cameras or motors, or call a model.

## Enforcement

`tests/test_builder_contract.py` checks that:

- no top-level module is named for a side or a known object,
- code in the layer packages contains no known object names and defines no side-named functions or classes,
- scripted task sequences (baselines) live only in `eval/`, and no other layer package imports `eval`.

Shared shapes (object states, regions, skill results, reason codes, frames and units) are defined in `harness/contracts.py`. Use them rather than inventing new ones. Add the names of new physical objects to `KNOWN_OBJECT_TERMS` in that test when they are introduced.
