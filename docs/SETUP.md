# Setting up your own arms

**Where this stands (v0.1).** The twin works for everyone. Your real arms can dance as soon as LeRobot's motor calibration is done. `./so101 calibrate` then measures your station with one sheet, and after that the agent can use the arms. Every station is a little different, so run the measurement on your own station before your first real task, and try the twin first.

Start with the twin either way (README, quick start). It runs the same skills and the same bench as the real arms.

## What you need

- **One or two SO-101 follower arms.** No leader arms: the model drives the arms, and nobody moves them by hand to teach them. Kits often come with leader arms for teleoperation; this project doesn't use them.
- **One overhead camera, required.** Mount it above the table, looking down, so that it sees both arms' working area. On the station this kit was built on, it sits on a tower between two arms on a rack.
- **Wrist cameras: one on each arm, for now.** Measuring the station uses them, and they check holds on soft things.
- **Any mounting.** Calibration measures where each arm's base sits, so no distance is written into the code.
- **The calibration sheet:** [Letter](../calibration/so101-charuco-letter.pdf) or [A4](../calibration/so101-charuco-a4.pdf), printed at 100%, or [a picture](../calibration/so101-charuco-screen.png) shown full-screen on a phone or tablet. It is for calibration only. Nothing on the table ever needs a marker.

Why the overhead camera is required: it gives one shared map of the table and both arms. `locate` turns a box on its picture into a position in millimetres; `changes` compares its pictures; calibration finds both arm bases from its one view. Wrist cameras move with the hands and can't do this yet.

**Not supported yet:** one-arm stations (the station file accepts them, but the bench and the twin are built for two arms so far), and stations without an overhead camera.

## Steps that work today

1. **Install LeRobot** with the SO-101 motor support, in the kit's environment:

   ```sh
   .venv/bin/python -m pip install -r requirements-real.txt
   ```

2. **Find each arm's serial port.** Run LeRobot's `lerobot-find-port` and unplug the arm's USB cable when it asks.

   **Which arm is "left".** The kit names the arms as the overhead camera sees them: stand behind the arms and look the way they reach. If you sit across the table facing the arms, they are swapped, and the kit's left arm is on your right. The photo in the README's Hardware section is labelled this way.

3. **Calibrate each arm's motors with LeRobot.** This is LeRobot's own step: you move the arm by hand through its range when it asks. Choose an id for each arm, such as `follower_left`; it becomes the arm's `lerobot_id`.

   ```sh
   .venv/bin/lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/tty.usbmodem... --robot.id=follower_left
   ```

   **Already calibrated with LeRobot?** Reuse those ids instead. Their files are in `~/.cache/huggingface/lerobot/calibration/robots/so_follower/`, one per id. Calibrating again moves each motor's zero point, and anything measured with the old one stops matching.

4. **Describe your hardware in a station folder.** Copy the example to `station/` at the top of the kit (this folder is never committed):

   ```sh
   cp -R stations/example-bimanual-rack station
   ```

   Then edit `station/station.toml`: each arm's `port` and `lerobot_id`, and each camera's `device` index. `./so101 cameras` takes one picture from each camera index, so you can see which index is which camera:

   - The overhead camera's picture shows the table and both arms.
   - To tell the wrist cameras apart, cover one wrist camera's lens and run `./so101 cameras` again: its picture goes dark.
   - A laptop's own camera, or a phone nearby (macOS Continuity Camera), can take an index too.
   - On macOS, the app that runs the command needs camera access (System Settings > Privacy & Security > Camera). If `cameras` says no camera opened, run it yourself in Terminal or iTerm, which ask the first time. An agent app's own shell may never be asked.

5. **Check:** `./so101 doctor`. It lists what is still missing. `./so101 hello --twin` shows the twin's arms dancing and drawing a heart, so you know the install works.

6. **The first dance.** Run `./so101 hello` yourself, in a terminal, with the arms in their folded rest pose. Each arm in turn switches on, rises, dances with small swings around its raised pose and folds again, while the other stays folded. The swings are a base turn of up to 20°, a wrist bend of up to 30°, a wrist twist of up to 60°, the jaw opening and closing, and a small bow, at a slow 30° a second. It asks you before anything moves. Clear about 40 cm around and above each arm first: the kit doesn't yet know what else is near the arms. If an arm goes anywhere you didn't expect, switch the power off.

At this point `doctor` still refuses the real arms for everything else, with this reason: *calibration.json is an example, measured on another station.* That is deliberate. The example's numbers describe where another station's arms and cameras sit. With them, your arms would reach for the wrong places. The dance uses none of them: only each motor's own calibration. Measuring the station, next, replaces the example's numbers with yours.

## Measuring the station

`./so101 calibrate` measures where your overhead camera, table and arms sit, with one sheet. It takes about 10 minutes, and your hands are only needed for the sheet.

1. **The sheet.** Print [`calibration/so101-charuco-letter.pdf`](../calibration/so101-charuco-letter.pdf) or [`calibration/so101-charuco-a4.pdf`](../calibration/so101-charuco-a4.pdf) at 100%, or show [`calibration/so101-charuco-screen.png`](../calibration/so101-charuco-screen.png) full-screen on a phone or tablet. Measure across five squares with a ruler and divide by five: printers often shrink a page a little. Lay the sheet flat in front of the arms, between them, where both can reach and the overhead camera sees all of it. Leave it there until the last step.

2. **The overhead camera's picture of it:**

   ```sh
   ./so101 calibrate sheet --square-mm 27.4
   ```

   This gives the station's frame (the sheet's own), the table, and where the overhead camera is. It also checks your camera's lens against the lens model the kit starts from. On a phone or tablet, add `--thickness-mm` with its thickness: the screen sits that far above the table.

3. **Each arm looks at the sheet with its wrist camera:**

   ```sh
   ./so101 calibrate arm --hand left
   ./so101 calibrate arm --hand right
   ```

   The arm switches on, rises, and holds its hand over the sheet at about 30 spots, slowly, while the other arm stays folded. Then it folds. At each spot the wrist camera sees the sheet's corners. Together they give where the arm's base sits and where its wrist camera sits on its hand. It asks you before it moves. This step needs a wrist camera on each arm.

4. **Save:**

   ```sh
   ./so101 calibrate save
   ```

   It shows what was measured and how well it fits, and writes `calibration.json` only if you agree. The old file is kept beside it.

`./so101 calibrate status` shows what is measured so far. Any step can be done again on its own. With your arms connected, do the real steps directly. No arms yet? Add `--twin` to every step to see how it goes: the twin has a sheet on its table, and its results never touch your station's files.

How well it works: in the twin, each base comes out within 5 mm and 1 degree of where the twin really has it. On real arms, expect several millimetres more, because an SO-101's joint readings put its hand about 8 mm from where its kinematics say. The skills allow for that: they feel for contact rather than trusting the numbers alone.

Not measured yet: the overhead camera's lens (the kit's lens model is checked against the flat sheet and kept if it fits well), and the joint limits (kept from the example; LeRobot's own motor calibration still limits each joint). Stations without wrist cameras can't do the arm step yet.

## Before the first real move

- Once the station is measured, run `./so101 hello` again before any task. Now both arms dance together, then draw a heart in the air in front of them as a relay: one arm draws its half from the top down and lifts clear, then the other draws from the bottom back up. It asks you in the terminal before anything moves, and it ends with the arms folded. Watch the two fingertips: both should pass through the same top and bottom points of the heart. If they miss each other by more than about a centimetre, the station's measurements are off.
- Record it: `./so101 record start` films the three cameras, logs every command and the joints, and makes one video at `./so101 record stop`. It also makes every picture come back in about a second instead of 7 to 10.
- Keep the arms' power switch within reach. Switching the power off stops everything at once. The arms then go limp and sink under their own weight, so keep the space under them clear.
- Clear the table of anything that isn't part of the task, and keep hands away while an arm moves.
- The kit's safety values are on by default: joint ranges, a speed limit, a torque cap and a current backstop while feeling for contact, and a keep-out that refuses moves bringing a hand within 70 mm of the other arm. They live in `motion/real_arm.py`. Changing them is a decision for the person who owns the arms, not for an agent.
- Fold the arms when you're done (`./so101 fold`). An arm left up keeps its motors on.
