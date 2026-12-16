"""so101: Python access to the two SO-101 arms and three cameras, for the code tool level.

Copied into each code-level trial folder as so101.py. Import it from scripts you write in that folder:

    import so101
    print(so101.state())
    so101.move_tip("right", x=40, y=-60, height=80)

Every function returns one dict: "ok" (True or False), "status", "reason" and its measurements (for
example r["tip"]). When ok is False, reason is a code, a colon and a sentence, and status "refused" means
nothing moved, so it is safe to try something else at once.
Distances are millimetres, angles degrees. Points are board millimetres: x to the right in the tower
picture, y negative away from the arms; "height" is millimetres above the table. The instructions say
more (docs/REAL_ARM_CODE.md). Standard library only.
"""

import json
import time
import uuid
from pathlib import Path

_INBOX = Path(__file__).resolve().parent / "code"
TIMEOUT_S = 600.0
HANDS = ("left", "right")
CAMERAS = ("tower", "left_wrist", "right_wrist")


def _call(op, **args):
    _INBOX.mkdir(exist_ok=True)
    name = f"{time.time_ns()}-{uuid.uuid4().hex[:6]}"
    tmp = _INBOX / f"{name}.tmp"
    tmp.write_text(json.dumps(dict(op=op, args={k: v for k, v in args.items() if v is not None})))
    tmp.rename(_INBOX / f"{name}.req.json")
    done = _INBOX / f"{name}.done.json"
    deadline = time.time() + TIMEOUT_S
    while not done.exists():
        if time.time() > deadline:
            raise TimeoutError("The arm server did not answer: the trial may have ended.")
        time.sleep(0.003)
    out = json.loads(done.read_text())
    done.unlink()
    return out


def state():
    """Both arms: motors on, folded, joint angles (deg; gripper 0-100), fingertip {x, y, height} and its
    tower pixel, jaw reading and gap (mm). No motion."""
    return _call("state")


def move_joints(hand, targets=None, by=None, speed=None):
    """Move joints to angles (targets={"elbow_flex": 30, ...}) and/or by changes (by={...}), in degrees.
    speed: degrees per second (default 60). Waits until the arm settles. The arm's first motion switches it
    on and raises it first."""
    return _call("move_joints", hand=hand, targets=targets, by=by, speed=speed)


def move_tip(hand, x, y, height, roll=None, max_tilt=60, speed=None):
    """Move the fingertip (the fixed jaw's tip) to board (x, y), height mm above the table, fingers as near
    to pointing down as the arm allows (at most max_tilt degrees from down). roll: wrist roll in degrees
    (default: the solver's choice). Reports where the tip arrived."""
    return _call("move_tip", hand=hand, x=x, y=y, height=height, roll=roll, max_tilt=max_tilt, speed=speed)


def move_both(left, right, speed=None):
    """Both arms in one simultaneous move. Each of left and right: {"x", "y", "height"[, "roll", "max_tilt"]}
    for a fingertip point, or {"joints": {...}} for joint angles."""
    return _call("move_both", left=left, right=right, speed=speed)


def jaw(hand, value=None, gap_mm=None):
    """Set the jaw opening: value 0-100, or gap_mm between the jaw tips."""
    return _call("jaw", hand=hand, value=value, gap_mm=gap_mm)


def open_jaw(hand, value=80):
    return _call("open_jaw", hand=hand, value=value)


def close_jaw(hand, soft=False):
    """Close the jaw. Reports the reading where it stopped, the gap, and grip: the measured verdict
    (holding, unconfirmed, empty or open). soft=True counts a close as far as on nothing as a soft hold."""
    return _call("close_jaw", hand=hand, soft=soft)


def sense(hand):
    """Joints, how hard each joint works (load offsets), lag behind the goal, servo currents, jaw reading,
    grip verdict and fingertip point, measured now. No motion."""
    return _call("sense", hand=hand)


def picture(name="picture"):
    """Pictures from all three cameras now, saved as .jpg files (paths in "photos"), plus a tower copy with a
    pixel grid and both fingertips marked ("tower_grid"). Open the files to see them."""
    return _call("picture", name=name)


def pixel_to_table(u, v, height=0):
    """The board (x, y) where the tower camera's ray through pixel (u, v) is height mm above the table."""
    return _call("pixel_to_table", u=u, v=v, height=height)


def table_to_pixel(x, y, height=0):
    """The tower pixel (u, v) that sees board (x, y) at height mm above the table."""
    return _call("table_to_pixel", x=x, y=y, height=height)


def wait(seconds=1.0):
    """Let time pass (at most 10 s): things settle, the arms hold where they are."""
    return _call("wait", seconds=seconds)


def fold(hand):
    """Fold the arm and switch its motors off. Fold both arms when you finish."""
    return _call("fold", hand=hand)
