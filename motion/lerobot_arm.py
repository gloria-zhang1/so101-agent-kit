"""Motor helpers for SO-101 follower arms through LeRobot (0.7.0).

These are the parts of the private station's `first_move.py` and `arm_wave.py` that the real-arm
driver (motion/real_arm.py) uses. They are copied unchanged, because they are proven on real
arms. Only one thing is new: each arm's serial port and LeRobot calibration id come from the
station file instead of being written in the code.

The fixed values below (speed caps, the folded rest pose, the joint check) are safety values. Change
them only with the project owner's approval.

FOLDED is the folded rest pose of the arms this kit was built on, in LeRobot degrees after
`lerobot-calibrate`. Other arms calibrated the same way should read close to it, but setup should
measure it on each new station (phase 3).
"""
from __future__ import annotations

import sys
import time

from world import station as stations

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

TICK_S = 0.05            # seconds between goals
MAX_JUMP = 5.0           # LeRobot never commands a joint further than this from where it is
LIMIT_MARGIN = 2.0       # stay this far inside the calibrated range
MAX_AHEAD = MAX_JUMP - 0.5   # the goal never gets further than this ahead of a joint

SWITCH_ON_TRIES = 3      # a motor now and then misses a message; ask again before giving up

# The motors themselves go no faster than this, in servo steps a second, whatever they are told.
# A motor that misbehaves is then slow enough to be caught early.
BODY_SPEED = 400         # 35 degrees a second
GRIPPER_SPEED = 1000

# The folded rest pose. The way up from it is clear; from anywhere else it is unknown.
FOLDED = {"shoulder_lift": -106.0, "elbow_flex": 96.0, "wrist_flex": 75.0}
FOLDED_WINDOW = {"shoulder_lift": 15.0, "elbow_flex": 15.0, "wrist_flex": 30.0}  # the gripper may hang a little high
DOWN_WINDOW = 25.0       # with the two big joints this close to folded, the arm can go limp safely

# The small move each joint is asked for while the arm is still folded, away from its end stop.
# The elbow and the shoulder lift carry the arm's weight and stop about 3 short of a goal, so they are
# asked for more.
CHECK_STEPS = {
    "gripper": 5.0,
    "wrist_flex": -4.0,
    "elbow_flex": -8.0,
    "shoulder_lift": 8.0,
    "shoulder_pan": 3.0,
}
CHECK_RAMP_TICKS = 6     # the small move is spread over this many ticks
CHECK_TICKS = 16         # and the joint gets this long (0.8 seconds) to make it
CHECK_SHARE = 0.3        # it must make at least this share of the move, the right way
CHECK_OVER = 2.0         # and go at most this far past what was asked,
CHECK_BACK = 3.0         # or this far the wrong way
CHECK_STRAY = 7.0        # the joints that are not being checked must stay this close to where they were

# Arm up: the upper arm a little back from vertical, the forearm steeply up, and the gripper tilted
# forward.
RAISED = {"shoulder_lift": -20.0, "elbow_flex": -45.0, "wrist_flex": 20.0}


def __getattr__(name):
    if name == "ARMS":
        return arms()
    raise AttributeError(name)


def arms(motors_only=False):
    """hand -> (serial port, LeRobot calibration id), from the station file. Refuses a station that
    can't run the real arms (placeholder ports, missing calibration), with the reasons. motors_only: only
    the ports and ids are needed (hello's dance on a station whose geometry isn't measured yet)."""
    s = stations.current()
    problems = s.motor_problems() if motors_only else s.problems()
    if problems:
        raise RuntimeError(f"The station in {s.folder} can't run the real arms yet: " + " ".join(problems))
    return {hand: (arm.port, arm.lerobot_id) for hand, arm in s.arms.items()}


class Disobeyed(Exception):
    """A joint did not make the small move it was asked for."""


def show(value: float) -> str:
    """A position to one decimal, with -0.0 shown as 0.0."""
    return f"{round(value, 1) + 0.0:.1f}"


def joint_limits(robot, joint: str) -> tuple[float, float]:
    """The calibrated range of a joint, in the units its positions are read in."""
    if joint == "gripper":
        return 0.0, 100.0
    calibration = robot.calibration[joint]
    ticks_per_turn = robot.bus.resolution(robot.bus.motors[joint].model) - 1
    half_range = (calibration.range_max - calibration.range_min) / 2 * 360 / ticks_per_turn
    return -half_range, half_range


def read_positions(robot) -> dict[str, float]:
    observation = robot.get_observation()
    return {joint: observation[f"{joint}.pos"] for joint in JOINTS}


def zero_turn_counts(robot) -> None:
    """Make every motor forget the turns it has counted. Send it with the motors off.

    A servo keeps counting turns when a joint is moved by hand past its encoder's zero. It then
    reads the right position but is a whole turn off inside, and at its first goal it runs until
    it hits its end stop. LeRobot has no call for this, so it goes to the bus.
    """
    robot.bus.disable_torque()
    failed = robot.bus._connected_bus.reset_turn_count([robot.bus.motors[joint].id for joint in JOINTS], retries=2)
    if failed:
        sys.exit(f"Could not zero the turn count of motors {sorted(failed)}: {failed}. Nothing was moved.")


def limit_speed(robot, limited: bool) -> None:
    """Cap the speed of every motor, or lift the cap again. The cap is forgotten when the arm loses power."""
    for joint in JOINTS:
        speed = GRIPPER_SPEED if joint == "gripper" else BODY_SPEED
        robot.bus.write("Goal_Velocity", joint, speed if limited else 0, normalize=False, num_retry=3)


def switch_on(robot) -> None:
    """Set the motors up and switch them on. A motor that misses a message is asked again."""
    for _ in range(SWITCH_ON_TRIES):
        try:
            robot.configure()
            return
        except ConnectionError as error:
            missed = error
            print("A motor missed a message while the motors were being switched on.")
            robot.bus.disable_torque(num_retry=3)  # all off before another try; the arm is folded
    sys.exit(f"{missed}\nThe motors would not switch on after {SWITCH_ON_TRIES} tries. Nothing was moved.")


def check_joints(robot, start: dict[str, float], joints: list[str] | None = None) -> None:
    """Ask each joint for a small move while the arm is still folded, and see that it obeys.

    Only the joint being checked is sent a goal. Raises Disobeyed as soon as any joint is not
    where it should be, with the goals that joint was sent and where it went.
    """
    sent: list[float] = []
    read: list[float] = []

    def trace(joint: str) -> str:
        goals = ", ".join(show(goal) for goal in sent)
        places = ", ".join(show(place) for place in read)
        return f"{joint} was sent the goals {goals}\nand was then at {places}"

    def walk(joint: str, begin: float, end: float) -> float:
        step = CHECK_STEPS[joint]
        position = start
        for tick in range(CHECK_TICKS):
            goal = begin + (end - begin) * min(1.0, (tick + 1) / CHECK_RAMP_TICKS)
            # A joint that lags must not be asked for more than LeRobot lets through in one message.
            goal = max(position[joint] - MAX_AHEAD, min(position[joint] + MAX_AHEAD, goal))
            robot.send_action({f"{joint}.pos": goal})
            time.sleep(TICK_S)
            position = read_positions(robot)
            sent.append(goal)
            read.append(position[joint])
            for other in JOINTS:
                travelled = position[other] - start[other]
                if other == joint:
                    the_right_way = travelled if step > 0 else -travelled
                    lost = not -CHECK_BACK <= the_right_way <= abs(step) + CHECK_OVER
                else:
                    lost = abs(travelled) > CHECK_STRAY
                if lost:
                    expected = goal if other == joint else start[other]
                    raise Disobeyed(
                        f"{other} went to {show(position[other])} when it should be near {show(expected)}.\n"
                        f"{trace(joint)}"
                    )
        return position[joint]

    for joint in joints or list(CHECK_STEPS):
        step = CHECK_STEPS[joint]
        sent.clear()
        read.clear()
        moved = walk(joint, start[joint], start[joint] + step) - start[joint]
        the_right_way = moved if step > 0 else -moved
        if not CHECK_SHARE * abs(step) <= the_right_way <= abs(step) + CHECK_OVER:
            raise Disobeyed(f"{joint} was asked to move {step:+.1f} and moved {moved:+.1f}.\n{trace(joint)}")
        back = walk(joint, start[joint] + step, start[joint])
        print(f"  {joint}: asked for {step:+.1f}, moved {moved:+.1f}, back at {show(back)}")
