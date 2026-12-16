"""Closed-loop hand moves through LiveSim's bounded velocity interface.

move_to() first asks IK whether the target is reachable at all; if not it
returns `unreachable` without moving. Given obstacles, a long move is predicted
before anything moves: the same control law is rolled out kinematically
through the same velocity-to-joint conversion LiveSim uses, and the hand's
sweep is checked against the obstacles (motion.clearance). A clear direct path
is taken as is; otherwise the hand crosses at a safe height (straight up if
needed, across, straight down); if no route clears, move_to returns `blocked`
without moving. The hand is driven in short 50 ms commands: a translation
toward the target and wrist rates toward the IK solution's wrist angles.
Every command goes through LiveSim.command, so the existing 30 mm/s, 90 mm and
15 deg/s limits still apply. Time is simulated time.
"""

import math

import mujoco as mj
import numpy as np

from harness.contracts import check_hand, failure, plain, success, to_mm
from motion.arm_index import ArmIndex
from motion.clearance import HandSweep, first_block
from motion.dls import bounded_dls, consistent_bounds
from motion.hands import HandMux
from motion.ik import angle_deg, point_xyz, solve_from


STEP_S = .05
MAX_SPEED_MM_S = 25.
MAX_WRIST_DEG_S = 10.  # per joint; the pair stays under the 15 deg/s combined limit
LONG_MOVE_MM = 30.     # longer moves travel in joint space and are checked for clearance
LINE_FINISH_MM = 25.   # a joint-space move finishes on a straight line from this distance
JOINT_GAIN = 3.
MAX_JOINT_DEG_S = 30.
RISE_MARGIN_M = .02    # a detour crosses at least this far above the highest grown obstacle
CROSSING_STEP_M = .015
WAYPOINT_TOL_MM = 10.  # a detour's intermediate waypoints need not be exact; the last leg is
SERVO_MAX_DEG_S = 42.  # LiveSim's per-joint rate bound when it converts a hand velocity to joints


def _sim_time(sim):
    return float(sim.data.time)


def contact_stops(sim, hand):
    """Proprioceptive sign that the hand is pressing on something: a jaw touches."""
    feedback = sim.diagnostics()["grippers"][hand]
    return feedback["fixed_jaw_contact"] or feedback["moving_jaw_contact"]


def _command(model, data, arm, mode, error_m, joint_error, wrist_error_deg, speed_mm_s, jacp):
    """The control law: hand velocity (mm/s) and wrist rates (deg/s) for one 50 ms step."""
    distance = 1000 * float(np.linalg.norm(error_m))
    if mode == "joint":
        qdot = np.clip(JOINT_GAIN * joint_error, -math.radians(MAX_JOINT_DEG_S), math.radians(MAX_JOINT_DEG_S))
        mj.mj_jacSite(model, data, jacp, None, arm.site)
        velocity = 1000 * jacp[:, arm.arm_dofs] @ qdot
        speed = float(np.linalg.norm(velocity))
        scale = min(1., speed_mm_s / speed) if speed > 1e-9 else 1.
        return velocity * scale, np.clip(np.degrees(qdot[3:5]) * scale, -MAX_WRIST_DEG_S, MAX_WRIST_DEG_S)
    velocity = error_m * 1000 * min(3., speed_mm_s / max(distance, 1e-6))
    return velocity, np.clip(2.5 * wrist_error_deg, -MAX_WRIST_DEG_S, MAX_WRIST_DEG_S)


def _joint_rates(model, data, arm, velocity_mm_s, rates_deg_s, jacp):
    """Joint rates for a commanded hand velocity and wrist rates, converted as LiveSim does."""
    mj.mj_jacSite(model, data, jacp, None, arm.site)
    jac = jacp[:, arm.arm_dofs]
    q = data.qpos[arm.qpos[:5]]
    bound = math.radians(SERVO_MAX_DEG_S)
    lower = np.maximum(-bound, (arm.limits[:5, 0] - q) / STEP_S)
    upper = np.minimum(bound, (arm.limits[:5, 1] - q) / STEP_S)
    lower, upper = consistent_bounds(lower, upper)
    qdot = np.zeros(5)
    qdot[3:5] = np.clip(np.radians(rates_deg_s), lower[3:5], upper[3:5])
    residual = np.asarray(velocity_mm_s, float) / 1000 - jac @ qdot
    qdot[:3] = bounded_dls(jac[:, :3], residual, lower[:3], upper[:3])
    return qdot


def predict(model, qpos, hand, target, plan_q, *, point="site", path="auto", speed_mm_s=MAX_SPEED_MM_S,
            tol_mm=3.):
    """Roll a move out kinematically: arm postures every 50 ms and the final qpos.

    It follows _drive's control law and LiveSim's velocity conversion, assuming the joints
    track their commands; contacts and stalls are not modelled.
    """
    arm = ArmIndex(model, hand)
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    target = np.asarray(target, float)
    goal_q = np.asarray(plan_q, float)[:5]
    jacp = np.zeros((3, model.nv))
    initial = 1000 * float(np.linalg.norm(target - point_xyz(data, arm, point)))
    mode = "joint" if path == "joint" or (path == "auto" and initial > LONG_MOVE_MM) else "line"
    samples = [(data.qpos[arm.qpos[:5]].copy(), None)]
    for _ in range(int((5. + 3.5 * initial / speed_mm_s) / STEP_S)):
        error = target - point_xyz(data, arm, point)
        distance = 1000 * float(np.linalg.norm(error))
        q = data.qpos[arm.qpos[:5]].copy()
        if distance <= tol_mm:
            break
        if mode == "joint" and (distance <= LINE_FINISH_MM or np.degrees(np.max(abs(goal_q - q))) <= 4.):
            mode = "line"
        velocity, rates = _command(model, data, arm, mode, error, goal_q - q, np.degrees(goal_q[3:5] - q[3:5]),
                                   speed_mm_s, jacp)
        data.qpos[arm.qpos[:5]] = q + _joint_rates(model, data, arm, velocity, rates, jacp) * STEP_S
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        samples.append((data.qpos[arm.qpos[:5]].copy(), None))
    return samples, data.qpos.copy()


def _arrives(model, qpos, hand, target, point, tol_mm):
    """Whether a predicted move's final posture puts `point` within tol_mm of target."""
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_kinematics(model, data)
    return 1000 * float(np.linalg.norm(point_xyz(data, ArmIndex(model, hand), point) - target)) <= tol_mm


def move_to(sim, hand, xyz_m, *, approach=None, opening=None, facing=None, point="site", grip="hold", mux=None,
            speed_mm_s=MAX_SPEED_MM_S, tol_mm=3., tol_deg=5., timeout_s=None, stop_check=None,
            stall_s=.6, ik=None, path="auto", obstacles=None, carried=None):
    """Move one hand so `point` ("site" or "tips") reaches xyz_m, optionally pointing along approach.

    path: "line" keeps the tool on a straight line (descents, pushes, lifts);
    "joint" moves the joints toward the planned posture (transit through free
    space, which avoids folding the arm onto a joint limit); "auto" uses joint
    paths for moves longer than 30 mm. A stalled straight line falls back to a
    joint path once.
    obstacles: motion.clearance.Obstacle boxes the hand must not sweep through on a
    long move; carried: (offset from the fingertips, half sizes) of a held object.
    Returns a SkillResult. Failure codes: unreachable, blocked, timeout, interrupted.
    """
    if path not in ("auto", "line", "joint"):
        raise ValueError("path is auto, line or joint.")
    check_hand(hand)
    mux = mux or HandMux(sim)
    arm = ArmIndex(sim.model, hand)
    target = np.asarray(xyz_m, dtype=float)
    plan = ik or solve_from(sim, hand, target, approach=approach, opening=opening, facing=facing, point=point,
                            tol_mm=tol_mm, tol_deg=tol_deg)
    if not plan["ok"]:
        return failure("unreachable", plan["reason"], target_mm=to_mm(target), ik=plan)
    drive = dict(point=point, grip=grip, mux=mux, stop_check=stop_check, stall_s=stall_s, speed_mm_s=speed_mm_s)
    initial = 1000 * float(np.linalg.norm(target - point_xyz(sim.data, arm, point)))
    if not obstacles or not (path == "joint" or (path == "auto" and initial > LONG_MOVE_MM)):
        return _drive(sim, hand, arm, target, plan, approach=approach, tol_mm=tol_mm, tol_deg=tol_deg,
                      timeout_s=timeout_s, path=path, **drive)
    route = plan_route(sim, hand, arm, target, plan, approach=approach, opening=opening, facing=facing,
                       point=point, obstacles=obstacles, carried=carried, path=path, speed_mm_s=speed_mm_s,
                       tol_mm=tol_mm, tol_deg=tol_deg)
    if route["kind"] == "blocked":
        if route["blockers"] == [route["obstacle"]] and route["unreachable"]:
            sentence = (f"The direct path passes through {route['obstacle']} (as perceived, with a safety margin), and "
                        f"the {hand} hand cannot reach a crossing height above it at the target. Nothing moved.")
        else:
            sentence = (f"Every route to the target passes through {', '.join(route['blockers'])} (as perceived, "
                        "with a safety margin), even crossing above. Nothing moved.")
        return failure("blocked", sentence, target_mm=to_mm(target), obstacle_id=route["obstacle"],
                       blockers=route["blockers"], crossing_unreachable=route["unreachable"], route="blocked",
                       hand_moved=False)
    if route["kind"] == "direct":
        result = _drive(sim, hand, arm, target, plan, approach=approach, tol_mm=tol_mm, tol_deg=tol_deg,
                        timeout_s=timeout_s, path=path, **drive)
        result["measurements"]["route"] = "direct"
        return result
    start = _sim_time(sim)
    legs = list(route["legs"]) + [(target, plan, approach, "line")]
    for index, (via, leg_plan, leg_approach, leg_path) in enumerate(legs):
        last = index == len(legs) - 1
        result = _drive(sim, hand, arm, via, leg_plan, approach=leg_approach,
                        tol_mm=tol_mm if last else max(tol_mm, WAYPOINT_TOL_MM),
                        tol_deg=tol_deg if last else max(tol_deg, 8.),
                        timeout_s=timeout_s if last else None, path=leg_path, joint_fallback=False, **drive)
        if not result["ok"]:
            break
    result["measurements"].update(plain(dict(route="detour", avoided=route["avoided"], lifted=route["lifted"],
                                             crossing=route["crossing"], height_mm=round(1000 * route["height_m"], 1),
                                             seconds=round(_sim_time(sim) - start, 3))))
    return result


def plan_route(sim, hand, arm, target, plan, *, approach, opening, facing, point, obstacles, carried=None,
               path="auto", speed_mm_s=MAX_SPEED_MM_S, tol_mm=3., tol_deg=5.):
    """Choose how a long move gets to target without sweeping through obstacles.

    The direct path is tried first. Otherwise the hand crosses at a safe height:
    straight up if it is lower than that, across to above the target (in joint space,
    or on a straight line when the joint path still dips into something), then
    straight down. Each leg is predicted from where the previous one ends.
    The final straight descent is checked against the obstacles without their safety margin
    (measured size and uncertainty only): it has to get close to its goal, and coming
    straight down does not sweep sideways into neighbours.
    Returns {"kind": "direct"}, {"kind": "detour", "legs": [(via, ik, approach, path)], ...}
    or {"kind": "blocked", "obstacle": id}.
    """
    model = sim.model
    tight = tuple(o.tight() for o in obstacles)
    sweep = HandSweep(model, hand, sim.data, carried)
    roll = dict(point=point, speed_mm_s=speed_mm_s)
    qpos = sim.data.qpos.copy()
    direct, _ = predict(model, qpos, hand, target, plan["q"], path=path, tol_mm=tol_mm, **roll)
    block = first_block(sweep, direct, obstacles)
    if block is None:
        return dict(kind="direct")
    here = point_xyz(sim.data, arm, point)
    forward = arm.tool_forward(sim.data)
    # Cross at the highest reachable height from the hand's own down to just above the tallest
    # grown obstacle the hand passes over (far from the base a straight-down hand cannot reach
    # high); rise higher last. Objects beside the route are left to the sweep check.
    under = [o for o in obstacles if _passes_over(o, here, target)]
    floor = max(target[2], max((o.top for o in under), default=-math.inf) + RISE_MARGIN_M)
    level = max(here[2], floor)
    heights = [level - k * CROSSING_STEP_M for k in range(int((level - floor) / CROSSING_STEP_M) + 1)]
    if heights[-1] > floor + 1e-6:
        heights.append(floor)
    leg_tol = dict(tol_mm=max(tol_mm, 5.), tol_deg=max(tol_deg, 8.))
    blockers, unreachable = [block["obstacle"]], 0
    for height in heights + [level + .03, level + .06]:
        legs, state, lifted = [], qpos, bool(height > here[2] + .005)
        if lifted:
            up = np.array([here[0], here[1], height])
            up_plan = solve_from(sim, hand, up, approach=forward, point=point, **leg_tol)
            if not up_plan["ok"]:
                unreachable += 1
                continue
            rise, state = predict(model, qpos, hand, up, up_plan["q"], path="line", tol_mm=5., **roll)
            if not _arrives(model, state, hand, up, point, WAYPOINT_TOL_MM):
                unreachable += 1
                continue
            hit = first_block(sweep, rise, obstacles, allow_end=False)
            if hit:
                blockers.append(hit["obstacle"])
                continue
            legs.append((up, up_plan, forward, "line"))
        over = np.array([target[0], target[1], height])
        over_plan = solve_from(sim, hand, over, approach=approach, opening=opening, facing=facing, point=point,
                               **leg_tol)
        if not over_plan["ok"]:
            unreachable += 1
            continue
        for crossing in ("joint", "line"):
            across, there = predict(model, state, hand, over, over_plan["q"], path=crossing, tol_mm=5., **roll)
            if not _arrives(model, there, hand, over, point, WAYPOINT_TOL_MM):
                unreachable += 1
                continue
            hit = first_block(sweep, across, obstacles, allow_start=not lifted, allow_end=False)
            if hit is None:
                descent, final = predict(model, there, hand, target, plan["q"], path="line", tol_mm=tol_mm, **roll)
                if not _arrives(model, final, hand, target, point, tol_mm + 2.):
                    unreachable += 1
                    continue
                hit = first_block(sweep, descent, tight, allow_start=False)
            if hit:
                blockers.append(hit["obstacle"])
                continue
            return dict(kind="detour", legs=legs + [(over, over_plan, approach, crossing)], height_m=float(height),
                        lifted=lifted, crossing=crossing, avoided=block["obstacle"])
    return dict(kind="blocked", obstacle=block["obstacle"], blockers=list(dict.fromkeys(blockers)),
                unreachable=unreachable)


def _passes_over(obstacle, start, end, step_m=.005):
    """Whether the straight line from start to end, seen from above, crosses the obstacle's footprint."""
    start, end = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    steps = max(1, int(np.linalg.norm(end - start) / step_m))
    c, s = math.cos(obstacle.yaw), math.sin(obstacle.yaw)
    for k in range(steps + 1):
        d = start + (end - start) * k / steps - np.asarray(obstacle.center[:2])
        if abs(c * d[0] + s * d[1]) <= obstacle.half[0] and abs(-s * d[0] + c * d[1]) <= obstacle.half[1]:
            return True
    return False


def _drive(sim, hand, arm, target, plan, *, approach, point, grip, mux, speed_mm_s, tol_mm, tol_deg, timeout_s,
           stop_check, stall_s, path, joint_fallback=True):
    """The closed loop that drives one hand to target along an already-solved IK plan.

    joint_fallback=False: a stalled straight line stops as blocked instead of trying an
    unchecked joint path (legs of a planned route).
    """
    wrist_goal = np.asarray(plan["q"][3:5])
    start = _sim_time(sim)

    def here(data):
        return point_xyz(data, arm, point)
    initial = 1000 * float(np.linalg.norm(target - here(sim.data)))
    if timeout_s is None:
        # Joint-space transit is not a straight line, so allow well over the straight-line time.
        timeout_s = 5. + 3.5 * initial / speed_mm_s
    status = None
    # Long free-space moves follow the joints toward the planned posture; the last
    # 25 mm (and every "line" move) is a straight line. A stalled line may hand over
    # to a joint path once; a stalled joint path hands over to the line.
    mode = "joint" if path == "joint" or (path == "auto" and initial > LONG_MOVE_MM) else "line"
    switches = 0
    goal_q = np.asarray(plan["q"][:5])
    jacp = np.zeros((3, sim.model.nv))
    best, best_time = math.inf, start
    try:
        while True:
            now = _sim_time(sim)
            error = target - here(sim.data)
            distance = 1000 * float(np.linalg.norm(error))
            q = arm.joint_q(sim.data)
            wrist_error = np.degrees(wrist_goal - q[3:5])
            joint_error = goal_q - q[:5]
            pointing = 0. if approach is None else angle_deg(arm.tool_forward(sim.data), approach)
            if distance <= tol_mm and (approach is None or pointing <= tol_deg or np.all(abs(wrist_error) < 2)):
                status = "reached"
                break
            if stop_check is not None and stop_check():
                status = "interrupted"
                break
            if now - start > timeout_s:
                status = "timeout"
                break
            if mode == "joint" and (distance <= LINE_FINISH_MM or np.degrees(np.max(abs(joint_error))) <= 4.):
                mode, best, best_time = "line", math.inf, now
            # Progress is measured in the terms of the current mode.
            progress = distance if mode == "line" else float(np.degrees(np.max(abs(joint_error))))
            if progress < best - .5:
                best, best_time = progress, now
            elif now - best_time > stall_s and (mode == "joint" or np.all(abs(wrist_error) < 2)):
                touching = contact_stops(sim, hand)
                # A jaw touching something is a real obstruction, unless the hand holds an object.
                if switches >= 2 or (touching and (grip != "close" or path == "line")) or (
                        mode == "line" and not joint_fallback):
                    status = "blocked"
                    break
                mode = "line" if mode == "joint" else "joint"
                switches += 1
                best, best_time = math.inf, now
                timeout_s += 3.
            velocity, rates = _command(sim.model, sim.data, arm, mode, error, joint_error, wrist_error, speed_mm_s,
                                       jacp)
            mux.command({hand: {"velocity_mm_s": velocity.tolist(), "grip": grip,
                                "wrist_pitch_deg_s": float(rates[0]), "wrist_roll_deg_s": float(rates[1])}},
                        STEP_S)
            sim.tick(STEP_S)
    finally:
        mux.settle(hand)
        mux.idle(STEP_S)
    final = 1000 * float(np.linalg.norm(target - here(sim.data)))
    measurements = dict(target_mm=to_mm(target), reached_mm=to_mm(here(sim.data)), error_mm=round(final, 2),
                        pointing_error_deg=None if approach is None else round(
                            angle_deg(arm.tool_forward(sim.data), approach), 2),
                        seconds=round(_sim_time(sim) - start, 3))
    if status == "reached":
        return success(**measurements)
    if status == "interrupted":
        return failure("interrupted", "An operator update or stop request ended the move.", **measurements)
    if status == "timeout":
        return failure("timeout", f"The hand was still {final:.1f} mm away when time ran out.", **measurements)
    contacts = sim.diagnostics()["grippers"][hand]
    touching = [jaw for jaw in ("fixed", "moving") if contacts[f"{jaw}_jaw_contact"]]
    detail = f" The {' and '.join(touching)} jaw reported contact." if touching else ""
    return failure("blocked", f"The hand stopped making progress {final:.1f} mm from the target.{detail}",
                   jaw_contact=touching, **measurements)


def wait(sim, seconds, mux=None):
    """Let physics settle with every hand on its standing behaviour."""
    mux = mux or HandMux(sim)
    end = _sim_time(sim) + seconds
    while _sim_time(sim) < end - 1e-9:
        mux.idle(STEP_S)
        sim.tick(STEP_S)


def radial(sim, hand, xyz_m):
    """Horizontal unit vector from the hand's arm base toward xyz_m."""
    arm = ArmIndex(sim.model, hand)
    base = sim.data.xpos[arm.root_body]
    delta = np.asarray(xyz_m, dtype=float)[:2] - base[:2]
    norm = np.linalg.norm(delta)
    return np.array([0., 1., 0.]) if norm < 1e-6 else np.array([delta[0]/norm, delta[1]/norm, 0.])


def pitched(direction, pitch_deg):
    """A pointing vector `pitch_deg` below the horizontal `direction` (90 = straight down)."""
    p = math.radians(pitch_deg)
    d = np.asarray(direction, dtype=float)
    return np.array([d[0]*math.cos(p), d[1]*math.cos(p), -math.sin(p)])
