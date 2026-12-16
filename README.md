# so101-agent-kit

Let an AI agent run your SO-101 robot arms. Describe a task in plain words, such as *"put the black tube into the white box"*, to the agent app you already use: Codex, Claude Code, Gemini CLI, Antigravity, Cursor, or any app that can run a shell command. Use whichever model you like. The model looks through the cameras, decides what to do, and acts through a harness of checked skills: grasp, pinch, carry, place, push, and more. Each skill reports what it measured and, when it fails, why.

No arms? The **twin**, a physics copy of the station, runs the same code on your laptop.

<p align="center">
  <img src="docs/images/hello.gif" width="720" alt="The twin's two SO-101 arms dance, then draw a heart in the air together, one half each; the overhead camera's view is in the corner">
  <br>
  <em><code>./so101 hello --twin</code>: the arms dance, then draw a heart together, one half each. Top right: what the overhead camera sees.</em>
</p>

**Status: v0.1.** The twin works for everyone, with no hardware. On real arms, every station is a little different, so we recommend two things before your first real task: run the station measurement on your own station (`./so101 calibrate`, see [Setup](docs/SETUP.md)), and try the twin first. This is a personal project shared as is.

## Quick start: the twin (no hardware)

You need macOS or Linux, Python 3.12 and git. No Python 3.12? [`uv`](https://docs.astral.sh/uv/) gets one for you (`uv venv --python 3.12 --seed .venv` in place of the `python3.12 -m venv .venv` line), or use the Python 3.12 inside an existing LeRobot conda environment (`~/miniforge3/envs/lerobot/bin/python -m venv .venv`).

```sh
git clone https://github.com/gloria-zhang1/so101-agent-kit.git
cd so101-agent-kit
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./so101 doctor
```

`doctor` should say the twin is ready. Then say hello:

```sh
./so101 hello --twin
```

In about half a minute the twin's arms switch on, dance, draw a heart in the air and fold. It films itself: open the `hello.mp4` it names. If that works, everything is installed.

Then look at the twin's table, the way the model will:

```sh
./so101 --twin --fresh look
```

It prints the paths of the pictures it took. Open `tower-grid.jpg`: that's what the model sees.

Now open your agent app **in this folder** and ask, for example:

> Use the twin. Put the black tube into the white box.

The agent reads `AGENTS.md`, then the operating guide, and gets to work: it looks, locates the tube, picks a hand, grasps, carries, checks the result and folds the arms. It runs as long as it needs, in your own session. There's no time limit. A task usually takes an agent a few minutes to twenty, sometimes longer: it thinks, looks at pictures and checks its work between moves, while each command itself takes a second or two. If you're only checking the install, `hello` is the quick test.

**How well it works today.** Before release, three fresh agents (Claude Sonnet) were given only that sentence. Two of the three got the tube into the box. Every run bumped the box on the way, which the strict check counts as a miss: `grasp` and `carry` don't yet notice a neighbour they touch. That is the first thing to improve. Each run's feedback also went into the guide and the bench.

## Use it from any agent app

There's nothing to wire up. Any agent that can read a file and run a command can drive the station: it reads [`AGENTS.md`](AGENTS.md) and runs `./so101`. The model you choose in the app is the brain.

| App | Start it | Choose the model | It reads |
| --- | --- | --- | --- |
| Codex | `codex` in this folder | Codex's model setting | `AGENTS.md` |
| Claude Code | `claude` in this folder | `/model` | `CLAUDE.md` → `AGENTS.md` |
| Gemini CLI | `gemini` in this folder | `/model` | `GEMINI.md` → `AGENTS.md` |
| Antigravity, Cursor | open this folder | the app's model menu | `AGENTS.md` (if it doesn't, say "read AGENTS.md first") |

The agent asks before its first move on the real arms. Every move in the twin goes ahead without asking.

To compare models on the same tasks, with recorded and graded trials, see [Compare models](#compare-models).

## How it works

<p align="center">
  <img src="docs/images/how-it-works.svg" width="860" alt="You tell your agent app what to do. The model you picked looks through the cameras, decides and acts by running ./so101 commands. The kit's harness (perception, world, skills, motion, eval) carries them out on the real SO-101 arms through LeRobot, or on the MuJoCo twin, and sends back photos, measurements and why a step failed.">
</p>

**Two jobs, kept apart.** The **run-time model** makes every decision during a task: which thing, which hand, which strategy, and what to do when something fails. The **builder** (you, or a coding agent you direct) improves the harness between tasks. The builder never writes a run-time decision into code: no object names, no left- or right-specific skills, no scripted "nudge, then grasp, then carry" sequences. If the model can't express a choice, the builder gives it a way to express it. The rules are in [`AGENTS.md`](AGENTS.md), and `tests/test_builder_contract.py` enforces the parts a test can check.

**Skills are contracts.** Every skill has inputs, preconditions, a postcondition and a check of that postcondition. It returns `{ok, reason, measurements}`. A failure reason starts with a code (`unreachable`, `landed_on_top`, `missed`, `slipped`, `hold_unconfirmed`…) and says what to try next. Contact is felt through the joints rather than assumed. Holds are measured against the jaw's own empty close. The skills are documented for the model in [`docs/OPERATING.md`](docs/OPERATING.md).

**One interface, twin or real.** The twin gives the arm driver the same interface as LeRobot's robot (bus reads and writes, goal caps), a simulated clock and rendered cameras. The same skill code runs on both, and the twin keeps its state between commands, like real arms that stay up between batches.

**The station file.** Nothing about one particular station is in the code. A station folder holds `station.toml` (arms, serial ports, LeRobot ids, camera indices) and `calibration.json` (table plane, lenses, where the overhead camera and each arm's base sit). The twin is built from the same file, so it matches the real station.

**Progress is measured by a stage ladder.** Each task run is scored by how far it got: see and choose, approach, contact, object moved, grasp and carry, placed, placed under the strict check. Three verdicts are kept apart: the model's own claim, the automatic grade (true poses in the twin; an independent vision judge on the real arms), and the person's grade. A tool returning `ok` is not success. The pictures are.

## How it was built

The kit comes from a private research station: two SO-101 follower arms on a rack about 285 mm apart, a camera on a tower between them looking down, and a camera on each wrist. The station's builder was a coding agent working under the contract above. The run-time models were frontier models in agent apps that knew nothing about the code: they read a markdown guide and ran shell commands.

The harness grew from the failures of those runs, one at a time:

- **The jaws meet only at their tips.** A plush ear pushed deep into the jaw was missed, so the guide now gives the gap behind the tips, and `pinch` takes soft things at the tips.
- **Contact is felt, with a backstop.** The arms feel for the table or a thing by watching the joints lag. The torque is capped while feeling, and a current limit ends a descent, after a shoulder servo tripped its own protection.
- **The arms keep out of each other's way.** A wrist camera nearly struck the folded other arm. A body model of both arms, cameras included, now refuses moves that bring them too close, before anything moves.
- **Check what else moved.** In early graded trials, every run that missed the strict grade had bumped something without noticing. `changes` compares overhead pictures, so the model can check before it claims success.
- **The twin is a rehearsal space, not a script.** The SO-101 model from MuJoCo Menagerie, placed where the real calibration puts the arms and cameras, lets people without arms use the kit, and lets a new skill prove itself with both hands and two objects before it touches real arms.

## Hardware

<p align="center">
  <img src="docs/images/real-station.jpg" width="620" alt="The real station: two white SO-101 follower arms folded on a printed base, a white tower between them with the overhead camera at the top, and a camera on a bracket at each wrist">
  <br>
  <em>The station this kit was built on: two SO-101 follower arms on a printed base, about 285 mm apart. The overhead camera sits on a tower between them, looking down at the table, and each wrist carries a small camera. The labels are the kit's names: it names the arms as the overhead camera sees them, so from the front they are swapped.</em>
</p>

v0.1 needs:

- **Two SO-101 follower arms.** No leader arms: the model drives the arms, and nobody moves them by hand. (One-arm stations are planned.)
- **One overhead camera, required.** It gives the model one shared map of the table and both arms.
- **A wrist camera on each arm.** Measuring the station uses them.
- **Any mounting.** `./so101 calibrate` measures where each arm sits, with one printed sheet (or a phone or tablet showing it).

[`docs/SETUP.md`](docs/SETUP.md) walks through connecting your own arms, and says plainly which steps exist today.

For the real arms, install LeRobot as well (large: it brings PyTorch):

```sh
.venv/bin/python -m pip install -r requirements-real.txt
```

The first real move needs only LeRobot's motor calibration: `./so101 hello` dances each arm in turn, slowly, while the other stays folded. It asks you in the terminal first. Once your station is measured, `./so101 hello` dances both arms together and draws the heart. Both fingertips should pass through the same top and bottom points of the heart, which shows the measurements are right.

## Agent skills

Five agent skills for recurring jobs live in [`.agents/skills/`](.agents/skills). They use the `SKILL.md` format: Codex, Gemini CLI and Antigravity read `.agents/skills`, and Claude Code reads the same folder through `.claude/skills`. They load when you work in this folder.

| Skill | For |
| --- | --- |
| `so101-operate` | Doing a task with the arms or the twin |
| `so101-add-robot-skill` | Adding or improving a robot skill under the builder contract, with its twin tests |
| `so101-describe-station` | Connecting your own arms and cameras |
| `so101-compare-models` | Benchmarking models on the same tasks |
| `so101-diagnose-run` | Working out why a run failed, and fixing it in the right layer |

To use them in other folders too, copy them to `~/.agents/skills/` (or `~/.claude/skills/` for Claude Code).

## Record a session

```sh
./so101 record start     # before the agent's first real command
./so101 record stop      # at the end: makes the video
```

A recording keeps the three cameras as video, every `./so101` command with its results and timing, and the joint readings. `record stop` then makes one video of it all: the cameras, what you asked, what the model said and ran, the bench's calls and results, and the joints. What the model said comes from your agent app's own session file (Claude Code and Codex so far), read on your computer.

Recording also makes the real arms quick to work with: the bench takes its pictures from the recording, about a second each instead of 7 to 10 seconds of opening the cameras. The agent is told to start one before its first real command. Sessions are kept in `runs/sessions/` (never committed). A minute of three cameras is about 80 MB.

## Compare models

`eval/agent_trial.py` starts Codex or Claude Code with a model you name, gives it a task, waits, and grades the result. Each trial is a folder with the prompt, the agent's transcript, every bench command and the grades.

```sh
.venv/bin/python -m eval.agent_trial run --agent claude --model <model> --tools skills --step 1 --seed 0 --twin --minutes 15
.venv/bin/python -m eval.agent_trial report
```

Trials use your own agent app's account. The `so101-compare-models` skill explains the tool levels and the task ladder.

## Safety

- Robot arms can pinch fingers and knock things over. Stay at the bench whenever the real arms might move, with the power switch in reach.
- The safety values are on by default and live in code (`motion/real_arm.py`, marked `SAFETY VALUE`): joint ranges, a speed limit, a torque cap and current backstop while feeling for contact, and a keep-out between the arms. Agents are told not to change them; changing them is the owner's decision.
- The real arms refuse to run on a station with placeholder ports or another station's measurements.
- Skills marked "twin only so far" haven't been tried on real arms. The agent asks before using one, and the person should watch.
- An arm left up keeps its motors on. The agent is told to fold the arms when it finishes and before any pause. Nothing folds them automatically yet.

The software comes with no warranty (see the license).

## Repository layout

| Path | What it is |
| --- | --- |
| `so101` | The one command: `./so101 doctor`, `./so101 [--twin] look`, … |
| `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` | What any agent reads first: operating vs. building, and the builder contract |
| `docs/OPERATING.md` | The run-time model's guide: commands, skills, frames, the gripper |
| `docs/SETUP.md` | Connecting your own arms and cameras |
| `docs/REAL_ARM_*.md` | Guides for the lower benchmark tool levels (raw joints, fingertip moves, Python) |
| `harness/` | The bench (`real_bench.py`), `doctor.py`, `hello.py`, the twin bench, shared shapes |
| `perception/`, `world/`, `skills/`, `motion/` | The harness layers |
| `sim_assets/` | The MuJoCo twin and the bundled SO-101 model |
| `eval/` | Tasks, graders, the trial launcher, session recording and its video |
| `stations/` | Example station folders; your own goes in `station/` (never committed) |
| `.agents/skills/` | Agent skills |
| `tests/` | About 300 tests; none open cameras or motors, or call a model |

## Tests

```sh
.venv/bin/python -m pytest              # everything: about 15 minutes, mostly the twin
.venv/bin/python -m pytest -m "not slow" # quicker
```

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the builder contract in [`AGENTS.md`](AGENTS.md) first. Replies may take a while.

Good first contributions: `grasp` and `carry` noticing a neighbour they bump, a one-arm twin, a guided lens step and an arm step without wrist cameras for `./so101 calibrate`, a Gemini CLI option in the trial launcher, and new robot skills that pass the twin's generality gate (a pivot with an uprightness check, a rim grasp, a thin-pouch grasp).

## Credits and license

- The SO-101 arm is by [The Robot Studio](https://github.com/TheRobotStudio/SO-ARM100) and [Hugging Face](https://github.com/huggingface/lerobot). The real arms run through [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0).
- The twin uses the SO-101 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101) (Apache-2.0), bundled in `sim_assets/robotstudio_so101/` with its license, and [MuJoCo](https://mujoco.org).
- `locate` can use [SAM 2](https://github.com/facebookresearch/sam2) (Apache-2.0) for outlines, when installed.

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
