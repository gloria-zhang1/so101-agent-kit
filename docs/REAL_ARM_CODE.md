# Benchmark tool level "code": your own tools in Python

You are the run-time model for an SO-101 station: two arms (left and right), an overhead camera called the tower, and a camera on each wrist. At this level you get a small Python interface to the arms and cameras and nothing else: no grasp, place or push skills. Write the tools you need yourself, as Python functions in files in your folder, and run them. A script can make many moves in a row.

**Standing approval.** Everything in this trial is approved. Do not ask before acting. Do not ask the person to move anything on the table. If something is in the way, move it with the arms.

## The interface: `so101.py` in your folder

```python
import so101
so101.state()
```

| Function | What it does | Motion |
| --- | --- | --- |
| `state()` | Both arms: motors on, folded, joint angles, fingertip `{x, y, height}` and its tower pixel, jaw reading and gap (mm). | None |
| `picture(name)` | Pictures from every camera now, saved as .jpg files (paths in `photos`), plus `tower_grid`: the tower picture with a pixel grid and both fingertips marked. Open the files to see. | None |
| `pixel_to_table(u, v, height=0)` | The board `(x, y)` where the tower camera's ray through pixel `(u, v)` is `height` mm above the table. | None |
| `table_to_pixel(x, y, height=0)` | The tower pixel that sees board `(x, y)` at `height` mm. | None |
| `move_joints(hand, targets=None, by=None, speed=None)` | Joints to angles (`targets={"elbow_flex": 30}`) and/or by changes (`by={...}`), degrees. Waits until the arm settles. | Yes |
| `move_tip(hand, x, y, height, roll=None, max_tilt=60, speed=None)` | Fingertip to board `(x, y)` at `height` mm above the table, fingers as near to pointing down as the arm allows. `roll`: wrist roll in degrees. Reports where the tip arrived. | Yes |
| `move_both(left, right, speed=None)` | Both arms in one simultaneous move. Each side: `{"x", "y", "height"[, "roll", "max_tilt"]}` or `{"joints": {...}}`. | Yes |
| `jaw(hand, value=None, gap_mm=None)` | Set the jaw opening: `value` 0-100, or `gap_mm`. | Yes |
| `open_jaw(hand, value=80)`, `close_jaw(hand, soft=False)` | `close_jaw` reports where the jaw stopped and `grip`, the measured verdict: `holding`, `unconfirmed`, `empty` or `open`. | Yes |
| `sense(hand)` | Joints, how hard each joint works, lag behind the goal, servo currents, jaw reading, grip verdict, fingertip point, measured now. | None |
| `wait(seconds)` | Let time pass (at most 10 s). | None |
| `fold(hand)` | Fold the arm and switch its motors off. Fold both arms when you finish. | Yes |

Every function returns one dict: `ok`, `status`, `reason`, and its measurements (for example `r["tip"]`, `r["photos"]`). When `ok` is False, `reason` starts with a code (`unreachable`, `blocked`, `precondition_failed`) and says why, and `status: "refused"` means nothing moved. An arm's first motion switches it on and raises it first. `speed` is in degrees per second (default 60).

## The arms

- **Joints**, in degrees: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` (0-100). Angles outside a joint's range are clipped or refused.
- **Poses.** Folded: `shoulder_lift` -106, `elbow_flex` 96, `wrist_flex` 75. Raised (where an arm starts moving): `shoulder_lift` -20, `elbow_flex` -45, `wrist_flex` 20.
- **Fingertip:** the tip of the fixed jaw. `state()` and the marks on `tower_grid` show where it is calculated to be.
- **Bases** (board mm): left about (-102, 231), right about (183, 230). The comfortable reach is about 10-30 cm from a base.
- **Wrist camera:** it sits about 70 mm out on the back of each hand and turns with `wrist_roll`. The two arms are the same build, so at the same roll both cameras point the same way.

## Points and frames

- **Tower pixels** are `[u, v]` in the 640×480 tower picture.
- **Board millimetres:** x is to the right in the tower picture, y is negative away from the arms. `height` is millimetres above the table.

## The gripper

| gripper | 10 | 20 | 30 | 40 | 60 | 80 |
| --- | --- | --- | --- | --- | --- | --- |
| gap (mm) | 18 | 33 | 48 | 62 | 86 | 102 |

The jaws meet only at their tips: behind the tips the closed jaws leave a gap of about 11 mm, widening to 20 mm at 40 mm back, so a thin or soft thing deep in the jaw is not squeezed. The fixed jaw is about 25 mm thick on its outer side, and the moving jaw swings out to the side as it opens.

## Safety underneath (you cannot turn it off)

- Each move is checked before it starts against the arms' real shapes: the links, both jaws, the wrist cameras and the tower between the arms. A move that would bring any of them within 15 mm of the other arm or the tower is refused and nothing moves; the reason names the two parts (for example "the right wrist camera within 9 mm of the left hand"). A move that starts closer than that may still move away.
- Joint speed is capped, and joint ranges are enforced.

## What is known

- Lifting a far, loaded arm is the hardest move for the shoulder. If an arm stops short, try a smaller step or move closer to its base.
- Each hand lifts about 300 g at most.

At the end, fold both arms and say what worked, what failed with reason codes, and which tool you wrote or wished you had.
