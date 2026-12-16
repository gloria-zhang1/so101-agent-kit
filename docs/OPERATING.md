# Operating the station: guide for the run-time model

You drive an SO-101 station: one or two follower arms (called `left` and `right`), an overhead camera called the **tower**, and perhaps a camera on each wrist. Or you drive its **twin**: a physics copy of the station that runs the same code with no hardware. The person gives you a task in plain words. **You work out how to do it.**

Use your tools to:
- see the table;
- choose hands, points, jaw directions and strategies;
- move objects that are in the way;
- try, look again and adjust.

## Twin or real arms

| Command | Drives | Use it when |
| --- | --- | --- |
| `./so101 --twin <command>` | the twin | The person has no arms, asks for the twin, or `./so101 doctor` says the real arms are not ready. |
| `./so101 <command>` | the real arms and cameras | The person asked for the real arms, and `./so101 doctor` says they are ready. |

**When the real arms are ready, work on them.** Don't run the task in the twin first: after your one question, go straight to the real table. The twin is for when there are no real arms, or the person asks for it.

**In the twin, just act.** Nothing physical can break.

**On the real arms, ask once, before the first `run` of the session.** Ask the person to confirm three things:
- they are at the bench and can reach the power switch;
- the table holds only what the task needs;
- nobody's hands are near the arms.

After their yes, do not ask before each `run`. Stop and ask again only when:
- an arm is stuck and `recover` does not free it, or a motor reports an error;
- you have failed 6 tries in a row on one task;
- you want to use a skill marked "twin only so far" on the real arms.

**Do not ask the person to rearrange the table.** If something is in the way, too far, or turned wrong, fix it with the arms. You can push it, nudge it, open the jaw on the free side, pick it up and move it, or use the other hand.

**Do not edit code during a task.** If a tool is genuinely missing or broken, say which and why, then carry on with what you have. Changing the harness is a separate job, with its own rules (`AGENTS.md`, "Building").

**Fold the arms when you finish, and before any pause longer than about 2 minutes** (`./so101 fold`). An arm left up keeps its motors on. Nothing folds it for you yet.

## Record the session, and keep the person's pace

**On the real arms, start a recording before your first command:**

```sh
./so101 record start
```

It films the three cameras for the whole session, logs every command and the joints, and makes one video of it all at the end. It also makes you much faster: while it records, every picture comes from the recording in about a second, instead of 7 to 10 seconds of opening the cameras for each command.

The shell that starts the recording needs camera access. If `record start` says no camera gave a picture, your own shell has none (common in desktop agent apps on macOS): ask the person to run `./so101 record start` in a terminal, or use your app's terminal panel for that one command. After that, run everything from your own shell as usual.

When the task is done and the arms are folded, run `./so101 record stop` and give the person the video's path. In the twin, recording is optional (`./so101 record start --twin`).

**The person is standing at the bench, so keep their pace.** In one early session the arms worked for 5 minutes of a 41-minute task; the rest was the model planning, rehearsing and narrating. So:

- **Ask your one question first**, in your first message, while you take the first look. Don't plan for ten minutes and then ask.
- **Don't rehearse in the twin.** When the real arms are ready, work on the real table from the start. In that early session the rehearsal took about 10 of the 41 minutes, on a copy of the table that had to be built first. Use the twin only when there are no real arms, or the person asks for it.
- **Use the whole skill, not its parts.** Moving one thing is one `carry` call, which checks each stage itself. Don't spell it out as hover, descend, close, lift, move and open in separate runs.
- **One run per thing moved, then one look.** Put what belongs together in one batch. Look at the result once, then decide the next batch.
- **Say little while you work:** one short line per batch on what you are doing and what you saw. Keep the full account for the end.
- **Read this guide once.** Don't re-read it, or the code, in the middle of a task.

A task that moves one thing should take a few minutes: a look, a locate or two, one run, one check.

## Where to start

Most tasks need only a few commands: `look`, `changes --mark start`, `locate` (the thing and where it goes), `run` with one or a few skills (`carry` picks up and puts down, checking each stage), `fold`, then `changes` to check what moved. The tables below have everything else; read a skill's row when you need it.

## Commands

Run every command from the kit's folder. Put `--twin` straight after `./so101` to use the twin; the twin takes the same commands.

| Command | What it gives you | Motion |
| --- | --- | --- |
| `./so101 look` | Tower picture plus a copy with a pixel grid and both fingertips' calculated positions (`tip_tower_px` is null while a fingertip is outside the picture, as a folded arm's often is). Also the wrist pictures and the arms' state. | None |
| `./so101 state` | Each arm: motors on or off, folded or not, joints, fingertip point (board mm and tower pixel). | None |
| `./so101 where --px U V --height-mm H` | Distance from each base, and whether each hand can hover over and grip the point, with how far the fingers tilt from vertical. | None |
| `./so101 locate --box X0 Y0 X1 Y1 --height-mm H` | Where a thing is, from a fresh tower picture: centre (board mm, on the table under it), footprint (long and short, mm), `yaw_deg` (its long side; 0 = left to right in the tower picture), top height, each hand's reach, and `located.jpg` with its outline drawn. Give a pixel box around the thing with a margin of about 10 px on every side (`--box`, best: the outline cannot go past it), or a pixel on it (`--px U V`). Give its height if you know it; otherwise it is guessed (±60 mm), and `descend` can measure the top. Outlines come from SAM 2.1 when it is installed, else from GrabCut, which can merge things that touch: separate them first, or use `where` on a pixel. In the twin, centres came within 9 mm with a box and a height. Tall things get footprints that are too large. `locate` cannot see heights: see "Heights you don't know" below. | None |
| `./so101 changes [--since NAME]`, `changes --mark NAME` | What changed on the table since a reference tower picture. Mark the table before you act: `--mark NAME` saves a reference now, and `--since NAME` compares with it. Resetting the twin with `--fresh` saves the mark `start` for you. The default reference is the newest mark from the last 12 hours, else the first `look` in that time (in a trial, the trial's start); the result says which it used. Lists each changed region: `box_px`, `centre_board_mm`, `size_mm`, and `moved_mm` when it can tell how far a thing moved. A region without `moved_mm` changed in look: gone, new, filled or turned. `picture` shows the reference and now side by side, regions numbered. It includes what you moved on purpose. The arms are left out, so **move the arms clear or fold them first**: whatever they cover is not compared. Shadows and anything off the table are left out too. | None |
| `./so101 run --calls '<JSON list>'` | Runs your calls in order, stops at the first failure, and prints each result. A batch with a malformed call is refused whole, before any arm switches on. After every call, each hand that was holding is measured again: if it let go, that call fails with `slipped`. Photos and `log.json` go to a new folder under `runs/real/`. | Yes |
| `./so101 fold [--hand right]` | Folds an arm that is up and switches its motors off. | Yes |
| `./so101 skills` | Every skill and command, with its arguments. | None |
| `./so101 record start`, `stop`, `status`, `video` | Records the session: the three cameras as video, every command and its results, the joints, and at `stop` one video with all of it and what you said. While it records, pictures take about a second. See "Record the session" above. | None |
| `./so101 hello` | The person's setup check: the arms dance, draw a heart in the air together, and fold. Not a task tool. `--twin` films it in the twin (about 30 s); run that to check an install. Before the station is measured, the real arms only dance, one at a time. On the real arms it asks the person in the terminal first; run it only when they ask, with `--yes` once they have agreed. | Yes |
| `./so101 cameras` | One picture per camera index, to check which device is which (real only). The indices live in `station/station.toml`. | None |
| `./so101 --twin --fresh look`, `./so101 --twin truth` | `--fresh` resets the twin to its scene file (`--scene FILE`, default `eval/real_scenes/desk.json`). The twin keeps its state between commands, like the real arms. `truth` gives the true object positions and is for grading only. Do not plan from it. | Twin only |

**Arms stay up between runs.** The arms you used stay where they are, holding, and the next `run` carries on from there. So you can act, `look`, and act again.

`run` options: `--speed` (deg/s, default 60), `--fold`, `--no-check`. Any call can also carry `"speed"`.

**Look at the pictures.** Every command that takes pictures prints their paths. Open them: they are how you see the table.

## Points and frames

- **Tower pixel.** `px: [u, v]` in the 640×480 tower picture marks the visible top of a thing. `height_mm` is its height above the table.
- **Board millimetres.** `xyz_mm` replaces `px`. These are the station board frame, set by the calibration sheet at setup: x is to the right in the tower picture, y is negative away from the arms, z is negative upwards, and the table is near z = 0 (setup measures it). With `height_mm`, `xyz_mm` names a thing standing on the table under that point. Without it, `xyz_mm` is an exact fingertip point.
- **Relative moves.** `dx_mm`, `dy_mm`, `dz_mm` use the table frame: x is to the right in the tower picture, y is away from the arms, z is up. Mind the signs: away from the arms is +y here but -y in board millimetres, and up is +z here but -z in board millimetres.
- **Directions on the table** (`across_deg`, `jaw_across_deg`): 0 = to the right in the tower picture, 90 = away from the arms, 180 = to the left, 270 = toward the arms.
- **Fingertips.** Positions are fingertip positions. The fingertip is the **fixed jaw's tip**, which is not the centre of the jaw. Each arm's fingertip estimate is measured at setup and saved between sessions, so you do not need to measure it.
- **From `locate` to a skill.** `locate` gives `centre_board_mm` (three numbers) and `top_height_mm`. Pass them unchanged as `xyz_mm` and `height_mm`.
- **Hands.** Every call takes `"hand": "left"` or `"right"`. The default is right.

## The gripper, and why it matters for planning

- The **fixed jaw** is about 25 mm thick on its outer side, and it comes down on the side opposite `across_deg` (`across_deg + 180`). The **moving jaw** swings out on the `across_deg` side, and how far depends on the opening:

  | gripper | 10 | 20 | 30 | 40 | 60 | 80 |
  | --- | --- | --- | --- | --- | --- | --- |
  | gap (mm) | 18 | 33 | 48 | 62 | 86 | 102 |

  So a grasp needs free table on **both** sides of the thing: about 25 mm on the fixed-jaw side, and the gap on the other side. If a neighbour is closer than that, push the thing away first, or open the moving jaw toward the free side.
- Narrow openings bring the moving jaw's curve down low, so on a tall thing it can land on top. `grasp` chooses an opening that allows for this unless you set `open`.
- When the jaw closes, `held_width_mm` tells you how wide the gripped thing is: a useful check that you hold what you meant to.
- **The jaws meet only at their tips.** Behind the tips, the closed jaws leave a widening gap:

  | Depth behind the tips | 0 mm | 5–10 mm | 15 mm | 40 mm |
  | --- | --- | --- | --- | --- |
  | Gap with the jaw fully closed | 6 mm | 11 mm | 15 mm | 20 mm |

  A thing thinner than the gap at its depth is not squeezed. Take thin or soft things at the tips (`pinch` presses in only 3 mm by default), or choose a thicker part. Thin soft parts such as ears, flaps and cloth edges squash below the gap; a limb, the body, or a two-hand hold is easier. In testing, a plush ear pressed 8 mm deep was missed, while an 11 mm cloth fold at the same depth was held.
- **Holding is measured.** `grip` compares the jaw with this hand's empty close, which is measured when the arm first switches on in a session (`empty_close` measures it again). Its `verdict`:
  - `holding`: the jaw stopped clearly above its empty close and is still pushing on something. A thin rigid thing that stops it just above the empty close also counts, when the jaw current (`current_ma`) is well above its empty-close current.
  - `unconfirmed`: the jaw stopped just above its empty close and the current is low. A soft thing squashed flat looks like this, and so does nothing.
  - `empty`: the jaw closed as far as it does on nothing.
  - `open`: the jaw sits where it was sent, so nothing holds it open.
- **Soft things.** A plush ear squashes flat and closes the jaw as far as nothing does. Grasp or close with `soft: true`: a close to the empty reading then gives `hold_unconfirmed` instead of `missed`. The hand counts as holding until you check. The jaw cannot see a soft thing slip later, so look again after a carry.
- **The wrist picture.** `grasp` saves one small `wrist_check` picture of the space between the jaw tips. The left half is from above the thing before the descent; the right half is after the lift. The thing in the right half means it came up with the hand. This is the only check that works for a soft thing.

## Skills for `run --calls`

**Look and sense**

| Skill | Arguments | What it does |
| --- | --- | --- |
| `photo` | `name` | Pictures from every camera now. |
| `sense` | `hand` | Joints, the load offset each joint needs (a load reading), lag, `holding` and `grip` (both measured now), servo currents, gripper value, fingertip point. Real arms also give motor temperatures and loads. |
| `descend` | `max_mm`, `fast_mm` (0) | Straight down until the fingertips touch something. Reports where, and how high above the table. `fast_mm` goes that far quickly first, without feeling: use it only through space you know is clear. `touch` says in one line what was felt: how far it went, how far the hand was held back, and the peak motor current. Touched or not, the hand ends 2 mm above where its fingertips stopped, not pressing. If the range ran out, a `held_back_mm` of 3 or more means it was touching right at the end: a larger `max_mm` finds it. A motor drawing over 1,500 mA also counts as contact (`stopped_by`: `current limit`). While it feels its way down, the shoulder and elbow are limited to 70 % of their torque, so contact stays gentle. If it stops well above where the surface should be with bare table under the jaws, the arm was held back by its own load or by something it met: check the wrist picture before trusting the height. `grasp`, `pinch`, `calibrate_tip` and `table_survey` feel for contact the same way, moving quickly to 20 mm above the expected surface first. |
| `calibrate_tip` | a bare table spot (`px` or `xyz_mm`) | Touches the table and records where the real fingertips are. The estimate is measured at setup and kept between trials, so it is not a routine step. Use it after an arm fault, after an arm was moved, or when touches land clearly off (more than about 10 mm from where the table or a thing should be). Pick bare table well clear of anything taller: the hand comes down from 40 mm up and is wider than the fingertip. It saves nothing and fails when the touch cannot have been the table: `blocked` (stopped on its way over the spot) or `landed_on_top` (touched something more than 25 mm above where the table should be). The fingertip estimate then stays as it was. A success reports `change_mm` from the previous value. The value depends on the arm's pose. On 2026-12-15 the right arm read −38.7 mm at one spot and −30.9 mm at a spot near its base, so touch near where you will work. `set_tip {tip_below_tool_mm}` sets the value by hand. |

**Move**

| Skill | Arguments | What it does |
| --- | --- | --- |
| `move_to` | point, `above_mm`, `across_deg` or `roll_deg`, `max_tilt_deg` (default 60), `straight` or `transit` | Fingertips to a point, fingers as close to pointing down as possible. `transit: true` rises, crosses at a travel height and comes down, so nothing sweeps through the table. |
| `hover` | as `move_to`, `above_mm` default 60 | |
| `path` | `points: [...]`, `straight` | Waypoints in order. |
| `move_by` | `dx_mm`, `dy_mm`, `dz_mm` | Straight relative move. |
| `lift` / `lower` | `mm` | Straight up or down. |
| `retreat` | `up_mm` (40), `back_mm` (60) | Up, then back toward the arm's own base. |
| `joints` | `targets` and/or `by` | Direct joint control. |
| `turn_wrist` | `across_deg`, `roll_deg` or `by_deg` | Turns the jaw. |
| `recover` | `open` (false), `lift_mm` (50) | After a stall: hold, optionally let go, lift clear, go to the raised pose. |
| `fold` | `hand` | Fold and switch off. |

**Manipulate**

| Skill | Arguments | What it does |
| --- | --- | --- |
| `grasp` | point, `width_mm` (across the jaw), `across_deg`, `open`, `grip_mm` (`"auto"` = feel for the table), `lift_mm` (80; it lifts lower where 80 is out of reach and reports `lifted.lift_mm`; 0 closes in place without lifting, which centres the thing between the jaws) | 1. Open, approach at a travel height, and come down with the fixed jaw beside the thing.<br>2. Feel for the table, close, lift, and check the hold.<br><br>`soft: true` for soft things. Reports `grip` and a `wrist_check` picture.<br><br>Failure codes: `landed_on_top` (the jaw came down on the thing or a neighbour), `missed`, `slipped`, `blocked`, `no_contact`, `hold_unconfirmed` (the jaw stopped at or just above its empty close: look at `wrist_check`; if the thing is held, `place` works as usual). |
| `pinch` | point, `height_mm` (its top), `width_mm`, `across_deg`, `open` (default from `width_mm`, else 30), `press_mm` (3), `lift_mm` (60), `soft` (default true) | For soft or bunched things (cloth, plush, a pouch), where `grasp`'s fixed jaw finds no free table beside the thing. 1. Open and come over the point with the open jaws centred on it.<br>2. Go down until the fingertips touch, press in, close and lift.<br><br>Reports `grip` and `wrist_check`, with `grasp`'s failure codes. A soft thing that tips over instead of pushing back gives `no_contact`. |
| `carry` | the thing as for `grasp` (`px` or `xyz_mm`, `height_mm`, `width_mm`, `across_deg`), `take` (`grasp` or `pinch`; `soft: true` picks pinch), the place (`to_px` or `to_xyz_mm`, `to_height_mm`), optional `box` (pixels around the thing, for re-locating), `repicks` (2), `check_box` (pixels around where it should end up), `place_tolerance_mm` (30) | Picks the thing up and puts it down, checking each stage. `failed_stage` says where it stopped: `reach`, `take`, `hold`, `move` or `placed`. Without `check_box`, nothing checks where the thing ended up: the result then carries `unverified`, and you check with the photos or `changes`. With `check_box`, `locate` finds the thing within `place_tolerance_mm` of the place; it does not check that the thing went *into* a container, or that nothing else moved. In the twin, a carry next to a box often nudged the box: check with `changes` (arms folded) before you claim placed.<br>1. Checks this hand can reach both ends before anything moves; if not, it is refused and nothing moves.<br>2. Takes the thing. A miss re-locates it (with `box`) and tries again.<br>3. Measures the hold. A soft hold stops here as `hold_unconfirmed`: look, then `place`.<br>4. Carries it and sets it down, with the drop check.<br>5. With `check_box`, `locate` confirms where it ended up.<br><br>In the twin it put a cube and a tube in the box with either hand. Which thing, which hand and where to put it are yours to choose. |
| `align` (twin only) | `hand`; first call: the thing's point (`px` or `xyz_mm`, from `locate`) and `height_mm`; second call: `wrist_px` (the thing, or the part to hold, in the wrist picture the first call returned); optional `tolerance_mm` (3), `max_moves` (10), `step_mm` (8) | Puts the open jaws right over a thing by the wrist camera, when the tower's position is a centimetre or two off (small things, a plush ear, a handle). Needs this hand's `teach_align` target.<br>1. The first call brings the open jaws about 70 mm above the thing and returns `wrist_picture`, with a blue cross where the thing should end up. It is `precondition_failed` until you point: the hand's shadow often lies at the cross, so `align` does not guess.<br>2. Point at the thing in that picture with `wrist_px`. `align` makes two small test moves, then corrects until the thing is on the cross. It holds the hand at the lean it was taught with, so on the cross means under the jaws.<br>3. It reports `thing_board_mm` (the thing's top, under the jaws), `left_mm` and `followed` (a picture with what it followed outlined in green). Check `followed`: if the outline is a shadow or a jaw, point again.<br><br>**Set aside on the real arms** (2026-12-13): in its first real test it moved centimetres on its own guesses after losing sight of the thing, so on the real arms it is refused and nothing moves. On the real arms, use `locate` with `grasp` or `pinch`, which feel for contact. In the twin: then `descend`, and `grasp` or `pinch` at `thing_board_mm`. In the twin it ended 1–6 mm from a cube or a tube with either hand, from about 2.5 cm off. A thing hidden behind a jaw is lost: move the hand a little and point again. |
| `teach_align` (twin only) | `hand`; first call: a thing to grasp (as for `grasp`: point, `height_mm`, `width_mm`, `across_deg`); second call: `wrist_px` | Teaches `align` where a thing under the jaws appears in this hand's wrist picture, once per hand (again if the camera is knocked). The first call closes on the thing where it lies (no lift), opens, centres the open jaws on it, rises 70 mm (`gap_mm`) and returns the wrist picture. The second call, pointing at the thing in that picture, saves the target. |
| `place` | target point, `height_mm` (its top), `above_mm` (50), `lower_mm`, `carry_clearance_mm` (60) | Carries at a travel height that clears what hangs below the jaw. The held thing's centre, not the jaw tip, goes over the target. Lowers, opens and rises. Fails with `slipped` if the thing fell out on the way. |
| `push` / `nudge` | point, `size_mm`, `contact_mm`, plus one of `to_px` / `to_xyz_mm` / `dx_mm,dy_mm` | The closed jaw comes down **behind** the thing and slides it. It needs `size_mm/2 + 25` mm of free table behind the thing. Pulling it toward the arm (`dy_mm` negative) is often the free side. |
| `gripper` / `open` / `close` | `value` or `gap_mm` / none, or `soft: true` | `close` reports `holding`, `held_width_mm` and `grip`. |
| `table_survey` | `hand`, `points` (3 or more bare spots, 6+ better: each `{px}` or `{xyz_mm}`), `above_mm` (40), `max_mm` (80) | Touches each spot and fits the plane the fingertips stopped on, against the calibrated table. Reports each spot's height error, `offset_mm` (a table offset plus the fingertip estimate's error), `tilt_deg` and `rms_mm`. Writes nothing. |
| `empty_close` | `hand` | Close the empty jaw and record where it stops. Every holding check compares against this reading. It runs at the session's first switch-on, with the arm raised. Gravity on the jaw shifts the reading with the pose, so it is best measured again with the fingers pointing down. A later close on nothing that reads lower replaces it automatically. Call it only with nothing in the jaw. |
| `handover` | `from`, `to`, point, `height_mm` | The giving hand sets the thing down at the point and moves away, then the other hand grasps it there. |
| `together` | `calls: [...]` (move_to, hover, move_by or joints, one per hand) | Both arms move at the same time. Before anything moves, both paths are checked against each other: if the arms would come within 70 mm of each other, it is refused and nothing moves. Move one arm at a time, or choose points farther apart. |
| `two_hand_grasp` (twin only so far) | point, `height_mm` (its top), `span_mm` (the thing's length between the hands), `axis_deg`, `squeeze_mm` (12), `lift_mm` (50) | Holds one wide thing between both hands without feeling for it:<br>1. Closed jaws come down 30 mm outside both ends (the left hand at the `-axis_deg` end).<br>2. They squeeze to `squeeze_mm` inside each end, gently (the load offsets are not grown).<br>3. They lift until the jaw tips are above its top.<br><br>It is held only if, after the lift, both hands still press inward, by similar amounts and by at least half of what the squeeze left them short, with their tips above its top and not pressing on each other. Otherwise it fails `missed` (it stayed down or slid) or `hold_unconfirmed` (they press lower down, or on each other: look with `changes` or the photos). Reports `squeeze_lag_mm`, `pressing_after_lift_mm`, `jaw_tip_height_mm` and `hands_gap_mm`. The point and `span_mm` must be right; `hold_between` feels for the ends instead.<br><br>In the twin (2026-12-15) it lifted and confirmed an otter-sized toy and a tissue-box-sized box at two places each (4 of 4). It claimed nothing it did not lift: a 250 g board (it slips), a 3 kg box, a board with a heavy block against one end, a bare table, and the board after an earlier grasp and fold, where the old check (each hand's whole tip error) had said ok. **On real arms it has not been tried yet: ask the person first, and have them watch.** `two_hand_place` puts the thing down. |
| `hold_between` (twin only so far) | point, `height_mm` (its top), `width_mm` (its extent along the axis: from `locate`'s footprint), `axis_deg` (table frame), optional `hands` (which hand takes the `-axis_deg` end; default the nearer), `squeeze_mm` (20), `lift_mm` (50), `contact_mm` (half its height, 8–40) | Holds one wide or soft thing between both hands, feeling for it:<br>1. Closed jaws come down 30 mm outside its two ends.<br>2. They step inward until each hand feels it, by the hand stopping short of where it was sent.<br>3. They squeeze `squeeze_mm` past that.<br>4. They lift until the jaw tips are above its resting top.<br><br>It is held only if both hands still press inward, by similar amounts, with their tips above its top. If they press but are lower, the result is `hold_unconfirmed`: look with `changes` or the photos. Reports `hands_apart_at_contact_mm`, which is the thing's width plus the hands' own thickness, more on tall things. The arms may not cross: each hand takes its own side, and a crossed `hands` is refused before anything moves.<br><br>In the twin (2026-12-14) it lifted an otter-sized toy (90×80×100 mm, 60 g) 4 of 4 times and a tissue-box-sized box (140×90×50 mm, 120 g) 4 of 4. It confirmed 7 of those 8; the eighth was honestly unconfirmed. It never claimed a 250 g, 22 mm board, which slips between the pointed tips. **On real arms it has not been tried yet: ask the person first, and have them watch.** `two_hand_place` puts the thing down. |
| `two_hand_place` | target point, `height_mm` | Carries what both hands hold, lowers it and lets go. |
| `wait` | `s` (at most 10) | |

Each result has the form `{ok, reason, measurements}`. A reason starts with a code and says what to try next. Measurements include photo paths, so look at them. A result of `ok` only means what the skill could check with the joints and the jaw. Confirm the outcome in the photos.


## What is known about the SO-101

- **Lifting under load.** Joints learn a load offset, and `sense` reports it. If a lift still stops short, use `recover`, lift less, or move the hand closer to the arm's base. Far reaches are the hardest for the shoulder.
- **Calibration.** Each arm's fingertip estimate is measured at setup and kept between sessions. On the station this kit was built on, repeat touches at one spot agreed within about 2 mm, and the estimate shifted a few mm with the arm's pose. Positions from tower pixels assume the calculated table height, so they may be off by 1–2 cm; check them with a hover photo. Contact skills feel for the real surface anyway.
- **Reach.** The comfortable reach is about 10–30 cm from an arm's base. Pull far things closer with `push` (`dy_mm` negative).
- **Clutter.** Things closer together than the jaw needs (see the gripper section) are the most common cause of failure in the twin. Separate them first. Point `across_deg` (the side the moving jaw swings out to, up to about 100 mm) at free table, never at a neighbour or a container's wall.
- **Heights you don't know.** The tower can't see how tall a thing is, and `locate`'s centre depends on the height you give, so give the best height you have. A thing lying down is as tall as it is thick (a lying tube: its diameter). If you don't know, hover above it and `descend`: the touch reports the height of what the fingertips met. For a container, touch its rim: `to_height_mm` for `carry` and `place` is the top the carried thing must clear there, so for a box it is the rim, not the floor.
- **`blocked`.** A move reports `blocked` when a joint was held back on the way. It doesn't say by what: look at the photos. Usually the arm or the held thing met something.
- **Cylinders.** Round things can pivot in the jaw and hang from it. Grip near the middle; `place` with `lower_mm` lowers them before letting go.
- **Ctrl+C** stops a run. The arms hold where they are.

## How to run a task

1. Run `look` and describe the table. Mark it with `changes --mark start` (a twin reset with `--fresh` does this for you). Choose the target, the hand and the destination, and say why. `locate` and `where` give each hand's reach and tilt: a hand that reaches both the thing and the place with fingers near vertical is usually the better one.
2. Act: one run per thing moved, using the whole skill (`carry`, `push`, `two_hand_grasp`) where one fits. Look at the photos after each run. When a call fails, its reason says what went wrong: change the plan, don't repeat the call.
3. A twin rehearsal only when the person asks for one: a scene file (like `eval/real_scenes/desk.json`) describes a table for the twin: `./so101 --twin --fresh --scene FILE look`.
4. After each run, report the furthest stage reached:
   - see and choose;
   - approach;
   - contact;
   - object moved;
   - grasp and carry;
   - placed.

   Keep your own claim separate. The person confirms what actually happened.

   Before you claim "placed", fold or move the arms clear and run `changes`. Check that nothing else moved: a container you bumped, a thing nudged aside. If something did, put it back, or say so in your note. In early trials, every run that missed the strict grade had moved something without noticing.
5. At the end, fold the arms, stop the recording (`./so101 record stop`) and write a short note, with the video's path:
   - what worked;
   - what failed, with reason codes;
   - which tool you wished you had.
