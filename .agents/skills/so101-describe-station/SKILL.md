---
name: so101-describe-station
description: Help someone describe their own SO-101 hardware in a station folder (arms, serial ports, LeRobot ids, camera indices) and check it with doctor. Use when the person wants to connect their own arms and cameras to so101-agent-kit.
---

# Describe a station

Follow `docs/SETUP.md` with the person. It is the source of truth: re-read it rather than working from memory.

1. Run `./so101 doctor` and tell the person, in plain words, what is ready and what is missing.
2. **What they have.** Ask how many follower arms (one or two), where the overhead camera is, and whether there are wrist cameras. v0.1 needs two arms and an overhead camera. Say plainly if their setup isn't supported yet.
3. **Install LeRobot** for the real arms: `.venv/bin/python -m pip install -r requirements-real.txt`. Downloads are large (PyTorch); say so and get their OK first.
4. **Ports.** They run `lerobot-find-port` themselves: it asks them to unplug a cable. Before you ask them to touch an arm, say which arm you mean in their terms: the kit's "left" is the left as the overhead camera sees it, so if they face the arms across the table it is the arm on **their right**. Point to the labelled photo in the README's Hardware section.
5. **Motor calibration** is LeRobot's step (`lerobot-calibrate`). First look in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`: if calibration files are already there, ask whether they belong to these arms and reuse their ids. Calibrating again moves each motor's zero point. Otherwise the person moves each arm by hand when LeRobot asks; you can't do it for them. Help them choose ids (`follower_left`, `follower_right`).
6. **The station folder.** Copy `stations/example-bimanual-rack` to `station/` and fill in `station/station.toml`: ports, ids, camera device indices. `./so101 cameras` takes one picture per index so you can both see which camera is which (it switches the cameras on; tell them first). The overhead picture shows the table and both arms. For the wrist cameras, ask them to cover one wrist camera's lens and run it again: that picture goes dark. On macOS, if it says no camera opened, your shell has no camera access: ask them to run `./so101 cameras` in a terminal, or use your app's terminal panel if it has one.
7. Run `./so101 doctor` again.

**The first dance.** When `doctor` says the arms are ready for their first dance, the person runs `./so101 hello` themselves in a terminal, with the arms folded and about 40 cm cleared around each. Each arm in turn dances with small swings and folds; it asks them before anything moves. Don't run it for them.

**Measuring the station.** For everything else, `doctor` refuses the real arms until the station is measured, because `calibration.json` is the example's, measured on another station. Never edit `calibration.json` by hand to make `doctor` pass: the arms would reach for the wrong places. Walk them through `./so101 calibrate` (docs/SETUP.md, "Measuring the station"):
- the sheet printed or on a screen, its square measured with a ruler, laid flat between the arms where the overhead camera sees it;
- `calibrate sheet --square-mm ...`, then `calibrate arm --hand left` and `--hand right`, which move the arms, so the person starts them in a terminal;
- `calibrate save`, which writes the file only when the person agrees.
With the arms connected, do the real steps directly; `--twin` is for trying it without arms. Once it's saved, `./so101 hello` dances both arms together and draws the heart. If the two fingertips don't pass the same top and bottom points, measure again.

Never move the arms or power them during setup unless the person asks and is at the bench.
