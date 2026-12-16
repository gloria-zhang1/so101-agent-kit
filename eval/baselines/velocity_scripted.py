"""A model-free scripted baseline: Cartesian P-loops through LiveSim.command, noisy perception only.

It reads the instruction to find the target (the first object label named)
and any zone, then runs a fixed sequence per task verb. It never reads the
simulator: object poses come from env.perception and hand state from
station.diagnostics(). The translation P-loop follows SimTools._move_hand in
station_agent_sim.py: velocity = error * min(3, speed / distance), 50 ms legs.

On every leg the active hand also gets wrist rates that keep its fingers
pointing straight down and its jaw axis at a requested heading; the other
hand is held at its start position, because a fresh command re-anchors both
arms at their measured (sagging) pose.
"""

import math
import re

import numpy as np

from harness.contracts import HANDS
from sim_assets.objects import TABLE_TOP_Z


LEG_S = .05
DIRECTIONS = {"+X": (1., 0.), "-X": (-1., 0.), "+Y": (0., 1.), "-Y": (0., -1.)}
BASE_XY = {HANDS[0]: (-.105, 0.), HANDS[1]: (.105, 0.)}   # arm bases in the station frame
TIP_RADIUS_M = .005       # rough radius of a fingertip
CLEAR_Z_M = .05           # travel height above the tallest object
WRIST_GAIN = 1.5          # deg/s of wrist rate per degree of error
WRIST_MAX_DEG_S = 10.
NEAR_REACH_M = .25        # inside this horizontal reach the fingers may tilt outward ...
MAX_NEAR_TILT_DEG = 40.   # ... by up to this much
WRIST_FLEX_GUARD_DEG = 88.
PUSH_ROUNDS = 3
JAW_MAX_GAP_M = .13       # tip gap that diagnostics() reports with the jaw fully open


def _wrap(angle_deg, period):
    return (angle_deg + period/2) % period - period/2


def _p_velocity(error_m, speed):
    distance = 1000*float(np.linalg.norm(error_m))
    if distance < 1e-6:
        return [0., 0., 0.]
    return (1000*np.asarray(error_m)*min(3., speed/distance)).tolist()


class Driver:
    """One active hand under a P-loop; the other hand holds its start position."""

    def __init__(self, env, hand):
        self.station = env.station
        self.hand = hand
        self.diag = self.station.diagnostics()
        self.home = {h: self.tip(h) for h in HANDS}
        self.heading_deg = None   # wanted jaw-axis heading seen from above, modulo 180

    # -- feedback
    def _gripper(self, hand=None):
        return self.diag["grippers"][hand or self.hand]

    def tip(self, hand=None):
        return np.array(self._gripper(hand)["tip_midpoint_world_m"])

    def gap_m(self):
        return self._gripper()["tip_gap_mm"]/1000

    def axis(self):
        return np.array(self._gripper()["opening_axis_world"])

    def fixed_tip(self):
        """Estimated fixed fingertip centre: the jaw axis points from it to the moving tip."""
        return self.tip() - self.axis()*(self.gap_m()/2 + TIP_RADIUS_M)

    def both_jaws(self):
        g = self._gripper()
        return g["fixed_jaw_contact"] and g["moving_jaw_contact"]

    def use(self, hand, travel_z):
        """Make `hand` the active hand, first lifting the current one clear and sending it home."""
        if hand == self.hand:
            return
        self.heading_deg = None
        self.move_to([*self.tip()[:2], max(travel_z, self.tip()[2])])
        self.move_to(self.home[self.hand])
        self.home[hand] = self.tip(hand)
        self.hand = hand

    # -- commands
    def _wrist(self):
        forward = np.array(self._gripper()["tool_forward_world"])
        radial = self.tip()[:2] - np.array(BASE_XY[self.hand])
        reach = float(np.linalg.norm(radial))
        radial /= max(reach, 1e-9)
        tilt = math.degrees(math.atan2(float(forward[:2] @ radial), -forward[2]))
        # Close to its base the wrist cannot point straight down: allow an outward tilt there.
        tilt -= MAX_NEAR_TILT_DEG*float(np.clip((NEAR_REACH_M - reach)/.07, 0., 1.))
        pitch = WRIST_GAIN*tilt
        if self.diag["joints"][self.hand]["wrist_flex"] > WRIST_FLEX_GUARD_DEG:
            pitch = min(pitch, 0.)
        roll = 0.
        axis = self.axis()[:2]
        if self.heading_deg is not None and np.linalg.norm(axis) > .3:
            heading = math.degrees(math.atan2(axis[1], axis[0]))
            roll = WRIST_GAIN*_wrap(self.heading_deg - heading, 180.)
        clip = lambda rate: float(np.clip(rate, -WRIST_MAX_DEG_S, WRIST_MAX_DEG_S))
        return dict(wrist_pitch_deg_s=clip(pitch), wrist_roll_deg_s=clip(roll))

    def step(self, velocity_mm_s, grip="hold"):
        commands = {}
        for hand in HANDS:
            if hand == self.hand:
                commands[hand] = dict(velocity_mm_s=[float(v) for v in velocity_mm_s], grip=grip, **self._wrist())
            else:
                commands[hand] = dict(velocity_mm_s=_p_velocity(self.home[hand] - self.tip(hand), 20.), grip="hold")
        self.station.command(commands, LEG_S)
        self.station.tick(LEG_S)
        self.diag = self.station.diagnostics()

    def move_to(self, goal, *, point="mid", speed=25., tol_mm=3., max_s=10., stall_s=1.2, grip="hold"):
        """P-loop a hand point ("mid" fingertip midpoint or "fixed" fingertip) to `goal`."""
        goal = np.asarray(goal, float)
        where = self.tip if point == "mid" else self.fixed_tip
        best, since = math.inf, 0.
        for _ in range(int(max_s/LEG_S)):
            error = goal - where()
            distance = 1000*float(np.linalg.norm(error))
            if distance <= tol_mm:
                return True
            if distance < best - 1.:
                best, since = distance, 0.
            else:
                since += LEG_S
                if since >= stall_s:
                    return False
            self.step(_p_velocity(error, speed), grip)
        return False

    def hold(self, seconds, grip="hold", until=None):
        anchor = self.tip()
        for _ in range(max(1, round(seconds/LEG_S))):
            self.step(_p_velocity(anchor - self.tip(), 20.), grip)
            if until is not None and until():
                return True
        return False

    def settle_wrist(self, max_s=8.):
        """Hold position until the fingers point down and the jaw axis has its heading."""
        def aligned():
            rates = self._wrist()
            return all(abs(r) < WRIST_GAIN*3 for r in rates.values())
        return self.hold(max_s, until=aligned)


# ---------------------------------------------------------------- reading the scene

def _named(instruction, items):
    """Items whose label appears in the instruction, in the order they are named."""
    found = [(instruction.find(item["label"]), item) for item in items]
    return [item for index, item in sorted((p for p in found if p[0] >= 0), key=lambda p: p[0])]


def _center_m(state):
    return np.array(state["center_mm"])/1000


def _size_m(state):
    return np.array(state["size_mm"])/1000


def _axes(state):
    yaw = math.radians(state["yaw_deg"])
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


def _extent_along(state, unit_xy):
    """Half the object's footprint length along a horizontal unit vector."""
    ax, ay = _axes(state)
    half = _size_m(state)[:2]/2
    return abs(unit_xy @ ax)*half[0] + abs(unit_xy @ ay)*half[1]


def _hand_for(x):
    return HANDS[1] if x >= 0 else HANDS[0]


def _travel_z(snapshot):
    tops = [o["center_mm"][2]/1000 + o["size_mm"][2]/2000 for o in snapshot["objects"]]
    return max([TABLE_TOP_Z] + tops) + CLEAR_Z_M


# ---------------------------------------------------------------- task sequences

def _touch(env, driver, target, snapshot):
    center, size = _center_m(target), _size_m(target)
    top = center[2] + size[2]/2
    driver.move_to([center[0], center[1], _travel_z(snapshot)], grip="close")
    driver.settle_wrist()
    driver.move_to([center[0], center[1], top + .02], speed=15.)
    driver.move_to([center[0], center[1], top - .01], speed=8., max_s=6., stall_s=.6)
    driver.hold(.3)
    driver.move_to([center[0], center[1], top + .05])


def _best_hand(points_xy):
    """The hand whose base is closest to the farthest of these table points."""
    return min(HANDS, key=lambda hand: max(np.linalg.norm(np.asarray(p) - BASE_XY[hand]) for p in points_xy))


def _push(env, driver, target, unit, distance_m, snapshot):
    """Push the target `distance_m` along a horizontal unit vector with the closed fingertips.

    Each round re-measures the target and pushes the remaining distance with
    whichever hand is better placed for that stroke."""
    unit = np.asarray(unit, float)
    reach = _extent_along(target, unit)
    travel = _travel_z(snapshot)
    goal = _center_m(target)[:2] + unit*distance_m
    seen = target
    for _ in range(PUSH_ROUNDS):
        center = _center_m(seen)[:2]
        # Push at the object's mid-height, wherever it rests now (table or another object).
        z = max(_center_m(seen)[2], TABLE_TOP_Z + .008)
        remaining = float((goal - center) @ unit)
        if remaining < .005:
            return
        start = center - unit*(reach + TIP_RADIUS_M + .02)
        end = center + unit*(remaining - reach - TIP_RADIUS_M)
        driver.use(_best_hand([start, end]), travel)
        driver.move_to([*start, travel], grip="close")
        driver.settle_wrist()
        driver.move_to([*start, z], speed=15., stall_s=.8)
        driver.move_to([*end, z], speed=12., tol_mm=2., max_s=20.)
        driver.move_to([*(driver.tip()[:2] - unit*.02), z], speed=10.)
        driver.move_to([*driver.tip()[:2], travel])
        seen = env.perception.track(target["id"]) or seen


def _pick_and_place(env, driver, target, zone, snapshot):
    center, size = _center_m(target), _size_m(target)
    ax, ay = _axes(target)
    # Close across the narrower horizontal side.
    across, width = (ax, size[0]) if size[0] <= size[1] else (ay, size[1])
    travel = _travel_z(snapshot)
    goal = np.array(zone["center_mm"][:2])/1000
    driver.use(_best_hand([center[:2], goal]), travel)
    driver.heading_deg = math.degrees(math.atan2(across[1], across[0]))
    driver.move_to([center[0], center[1], travel])
    driver.settle_wrist()
    driver.hold(3., grip="open", until=lambda: driver.gap_m() >= width + .03)
    # The jaw axis runs from the fixed tip to the moving tip: put the fixed tip just outside the near face.
    axis = driver.axis()[:2]
    axis /= np.linalg.norm(axis)
    grasp_z = max(center[2], TABLE_TOP_Z + .008)
    fixed = center[:2] - axis*(width/2 + TIP_RADIUS_M + .004)
    driver.move_to([*fixed, travel], point="fixed", speed=15.)
    driver.move_to([*fixed, grasp_z], point="fixed", speed=10., stall_s=.8)
    driver.hold(3., grip="close", until=driver.both_jaws)
    driver.hold(.5, grip="close")
    driver.move_to([*driver.tip()[:2], travel + .02], speed=12., grip="close")
    driver.move_to([goal[0], goal[1], travel + .02], speed=15., grip="close")
    driver.move_to([goal[0], goal[1], TABLE_TOP_Z + size[2]/2 + .005], speed=8., grip="close", stall_s=.8)
    driver.hold(1., grip="open")
    driver.heading_deg = None
    driver.move_to([*driver.tip()[:2], travel + .02], speed=12.)


def run(env):
    snapshot = env.perception.snapshot()
    instruction = env.instruction
    objects = _named(instruction, snapshot["objects"])
    zones = _named(instruction, snapshot["regions"])
    if not objects:
        return
    target = objects[0]
    env.declare_target(target["id"])
    driver = Driver(env, _hand_for(target["center_mm"][0]))
    verb = instruction.split()[0].lower()
    if verb == "touch":
        _touch(env, driver, target, snapshot)
    elif verb == "push":
        direction = re.search(r"\(([+-][XY])\)", instruction).group(1)
        distance_cm = float(re.search(r"(\d+(?:\.\d+)?) cm", instruction).group(1))
        _push(env, driver, target, DIRECTIONS[direction], distance_cm/100, snapshot)
    elif zones and (verb == "slide" or min(_size_m(target)[:2]) + .03 > JAW_MAX_GAP_M):
        # Too wide for the jaw: slide it into the zone instead.
        delta = np.array(zones[0]["center_mm"][:2])/1000 - _center_m(target)[:2]
        _push(env, driver, target, delta/np.linalg.norm(delta), float(np.linalg.norm(delta)), snapshot)
    elif verb in ("put", "take") and zones:
        _pick_and_place(env, driver, target, zones[0], snapshot)
    driver.move_to(driver.home[driver.hand])
