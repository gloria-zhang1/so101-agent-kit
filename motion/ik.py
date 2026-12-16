"""Inverse kinematics for one SO-101 hand, on a scratch copy of the model state.

The solver iterates the site and gripper Jacobians with the bounded damped
least squares solver, so joint limits always hold. It never moves the arm: it
answers "which joint angles would put this hand there, pointing that way?".

The SO-101 arm has five joints. Pan aims the arm's vertical plane, so a hand
can only point along that plane (radially) or straight down; roll then turns
the jaw about the pointing direction. Requests outside that are solved as
closely as possible and the leftover error is reported.
"""

import math

import mujoco as mj
import numpy as np

from motion.arm_index import ArmIndex
from motion.dls import bounded_dls


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-9:
        raise ValueError("Direction vectors must be finite and non-zero.")
    return v / n


def angle_deg(a, b):
    return math.degrees(math.acos(float(np.clip(np.dot(_unit(a), _unit(b)), -1, 1))))


def opening_axis(data, arm):
    """Unit vector from the fixed to the moving fingertip: the direction the jaw opens."""
    fixed, moving = arm.tip_geoms
    return _unit(data.geom_xpos[moving] - data.geom_xpos[fixed])


def point_xyz(data, arm, point):
    """World position of a hand point: "site", "tips", or a hand surface (motion.hand_surfaces)."""
    if point == "tips":
        return arm.tip_mid(data)
    if point == "site":
        return arm.site_xyz(data)
    if hasattr(point, "world"):
        return point.world(data, arm)[0]
    raise ValueError("point is 'site', 'tips' or a hand surface.")


def solve(model, hand, xyz_m, *, approach=None, opening=None, facing=None, seed_q=None, point="site",
          tol_mm=1.5, tol_deg=3., iterations=400, approach_weight=.12, opening_weight=.15, facing_weight=.15):
    """Joint angles that place the hand's `point` at xyz_m.

    point: "site", "tips", or a hand surface from motion.hand_surfaces.
    approach: desired tool pointing direction (unit vector, station frame), or None.
    opening: desired jaw opening direction (only its part perpendicular to approach counts).
    facing: desired outward direction of the surface given as `point`, or None.
    seed_q: starting joint angles (6, radians); defaults to the model's qpos0.
    Returns a dict with ok, q (6 values, the jaw kept at the seed), position and
    angle errors, and a reason when not ok.
    """
    arm = ArmIndex(model, hand)
    data = mj.MjData(model)
    if seed_q is not None:
        data.qpos[arm.qpos] = seed_q
    target = np.asarray(xyz_m, dtype=float)
    if facing is not None and not hasattr(point, "world"):
        raise ValueError("facing needs a hand surface as the point.")
    want_facing = None if facing is None else _unit(facing)
    want_approach = None if approach is None else _unit(approach)
    want_opening = None
    if opening is not None:
        o = np.asarray(opening, dtype=float)
        if want_approach is not None:
            o = o - np.dot(o, want_approach) * want_approach
        want_opening = _unit(o)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    lower, upper = arm.limits[:5, 0], arm.limits[:5, 1]
    best = None
    for step in range(iterations):
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        here = point_xyz(data, arm, point)
        error = target - here
        rows, residual = [], []
        if point == "site":
            mj.mj_jacSite(model, data, jacp, jacr, arm.site)
        else:
            # Tips and surfaces move with a jaw body; use its Jacobian at that point.
            body = point.body_id(arm) if hasattr(point, "body_id") else arm.gripper_body
            mj.mj_jac(model, data, jacp, jacr, here, body)
        rows.append(jacp[:, arm.arm_dofs].copy())
        residual.append(error)
        forward = arm.tool_forward(data)
        approach_err = 0. if want_approach is None else angle_deg(forward, want_approach)
        opening_err = facing_err = 0.
        if want_approach is not None or want_opening is not None or want_facing is not None:
            mj.mj_jacBody(model, data, None, jacr, arm.gripper_body)
            rot = jacr[:, arm.arm_dofs].copy()
            if want_approach is not None:
                rows.append(approach_weight * rot)
                residual.append(approach_weight * np.cross(forward, want_approach))
            if want_opening is not None:
                current = opening_axis(data, arm)
                # Jaws are symmetric: opening along -o is as good as along o.
                if np.dot(current, want_opening) < 0:
                    current = -current
                opening_err = angle_deg(current, want_opening)
                rows.append(opening_weight * rot)
                residual.append(opening_weight * np.cross(current, want_opening))
            if want_facing is not None:
                normal = point.world(data, arm)[1]
                facing_err = angle_deg(normal, want_facing)
                rows.append(facing_weight * rot)
                residual.append(facing_weight * np.cross(normal, want_facing))
        distance_mm = 1000 * float(np.linalg.norm(error))
        score = distance_mm + .5 * approach_err + .2 * opening_err + .3 * facing_err
        q = data.qpos[arm.qpos].copy()
        if best is None or score < best[0]:
            best = (score, q, distance_mm, approach_err, opening_err, facing_err)
        if (distance_mm <= tol_mm and approach_err <= tol_deg and opening_err <= 2 * tol_deg
                and facing_err <= 2 * tol_deg):
            break
        jac = np.vstack(rows)
        goal = np.concatenate(residual)
        dq = bounded_dls(jac, goal, lower - q[:5], upper - q[:5], damping=.02)
        largest = float(np.max(np.abs(dq))) if dq.size else 0.
        if largest > math.radians(8):
            dq *= math.radians(8) / largest
        data.qpos[arm.qpos[:5]] = np.clip(q[:5] + dq, lower, upper)
    _, q, distance_mm, approach_err, opening_err, facing_err = best
    ok = (distance_mm <= tol_mm and approach_err <= tol_deg and opening_err <= 2 * tol_deg
          and facing_err <= 2 * tol_deg)
    reason = None
    if not ok:
        reason = (f"Closest pose leaves {distance_mm:.1f} mm of position error, {approach_err:.1f} deg of "
                  f"pointing error and {opening_err:.1f} deg of jaw-direction error")
        reason += f" and {facing_err:.1f} deg of surface-facing error." if want_facing is not None else "."
    return dict(ok=ok, q=q.tolist(), position_error_mm=round(distance_mm, 2),
                approach_error_deg=round(approach_err, 2), opening_error_deg=round(opening_err, 2),
                facing_error_deg=round(facing_err, 2), reason=reason)


def solve_from(sim, hand, xyz_m, *, restarts=6, **kwargs):
    """Solve from the simulator's current joint angles; if that fails, retry from
    a few fixed, spread-out starting poses and keep the best answer.

    The restarts use a fixed seed, so the same request always gets the same answer.
    """
    arm = ArmIndex(sim.model, hand)
    current = sim.data.qpos[arm.qpos].copy()
    best = solve(sim.model, hand, xyz_m, seed_q=current, **kwargs)
    if best["ok"]:
        return best
    rng = np.random.default_rng(0)
    lower, upper = arm.limits[:5, 0], arm.limits[:5, 1]
    for _ in range(restarts):
        seed = current.copy()
        seed[:5] = lower + rng.random(5) * (upper - lower) * .8 + (upper - lower) * .1
        result = solve(sim.model, hand, xyz_m, seed_q=seed, **kwargs)
        if result["ok"]:
            return result
        if (result["position_error_mm"] + result["approach_error_deg"]
                < best["position_error_mm"] + best["approach_error_deg"]):
            best = result
    return best
