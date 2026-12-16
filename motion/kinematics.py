"""Offline SO-101 kinematics in one arm's URDF base_link frame.

The tool point is the origin of gripper_frame_link. The jaw opening does not
move that model frame. Joint inputs are URDF angles in degrees and positions
are meters. IK holds wrist_roll at the supplied seed and leaves pitch free.

Joint data extracted from TheRobotStudio/SO-ARM100, file blob
9552a231d8b23bed68ec15779eba620c5d875ec4:
https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf
"""

import argparse
from dataclasses import dataclass
import math

import numpy as np


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# URDF joint origin xyz (m), origin rpy (rad), and angle limits (rad), in
# chain order. All five revolute joints turn about their local +z axis.
_CHAIN = (
    ((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159), (-1.91986, 1.91986)),
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0), (-1.74533, 1.74533)),
    ((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708), (-1.69, 1.69)),
    ((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708), (-1.65806, 1.65806)),
    ((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159), (-2.74385, 2.84121)),
)
_TIP = np.array((-0.0079, -0.000218121, -0.0981274))
_LIMITS = np.array([limits for _, _, limits in _CHAIN])


def _rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))


def _origin_rotation(rpy):
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    rx = np.array(((1, 0, 0), (0, cr, -sr), (0, sr, cr)))
    ry = np.array(((cp, 0, sp), (0, 1, 0), (-sp, 0, cp)))
    return _rz(y) @ ry @ rx


_ORIGINS = [(np.array(xyz), _origin_rotation(rpy)) for xyz, rpy, _ in _CHAIN]


def _pose_and_axes(q):
    pos = np.zeros(3)
    rot = np.eye(3)
    origins, axes = [], []
    for angle, (xyz, rotation) in zip(q, _ORIGINS, strict=True):
        pos = pos + rot @ xyz
        rot = rot @ rotation
        origins.append(pos)
        axes.append(rot[:, 2])
        rot = rot @ _rz(angle)
    return pos + rot @ _TIP, np.array(origins), np.array(axes)


def _angles(joints_deg):
    q = np.radians(np.asarray(joints_deg, dtype=float))
    if q.shape != (5,) or not np.isfinite(q).all():
        raise ValueError("Supply five finite joint angles in degrees.")
    if np.any(q < _LIMITS[:, 0] - 1e-12) or np.any(q > _LIMITS[:, 1] + 1e-12):
        raise ValueError("A joint angle exceeds its nominal URDF limit.")
    return q


def forward(joints_deg):
    """Return the nominal gripper-frame origin in base coordinates (meters)."""
    return _pose_and_axes(_angles(joints_deg))[0]


@dataclass(frozen=True)
class Solution:
    joints_deg: tuple[float, ...]
    xyz_m: tuple[float, ...]
    error_m: float


def inverse(xyz_m, seed_deg=(0, 0, 0, 0, 0), tolerance_m=0.0005) -> Solution:
    """Find a bounded position solution with damped least squares, or raise."""
    target = np.asarray(xyz_m, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Supply three finite base coordinates in meters.")
    if not math.isfinite(tolerance_m) or not 0 < tolerance_m <= 0.01:
        raise ValueError("Choose a positive position tolerance up to 0.01 m.")
    seed = _angles(seed_deg)
    # A conservative necessary reach condition from the first revolute pivot.
    chain_length = sum(np.linalg.norm(offset) for offset, _ in _ORIGINS[1:]) + np.linalg.norm(_TIP)
    offset = target - _ORIGINS[0][0]
    if math.hypot(*offset) > chain_length + tolerance_m:
        raise ValueError("Target exceeds the nominal arm's maximum reach.")

    yaw = np.clip(-math.atan2(offset[1], offset[0]), *_LIMITS[0])
    # Try the supplied posture first; alternate elbow configurations help at
    # folded singularities and near joint limits. Keep the seed's roll fixed.
    starts = [seed]
    for pitch_deg in ((-40, 65, -35), (30, -70, 45), (55, 55, -65), (-60, -50, 60)):
        starts.append(np.array([yaw, *np.radians(pitch_deg), seed[-1]]))
    best_error = math.inf
    for start in starts:
        q = start.copy()
        for _ in range(90):
            pos, origins, axes = _pose_and_axes(q)
            displacement = target - pos
            error = np.linalg.norm(displacement)
            best_error = min(best_error, error)
            if error <= tolerance_m:
                return Solution(tuple(np.degrees(q).tolist()), tuple(pos.tolist()), float(error))
            # The position derivative for a revolute axis is axis × lever arm.
            jac = np.cross(axes[:4], pos - origins[:4]).T
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.004**2 * np.eye(3), displacement)
            step *= min(1.0, 0.32 / max(np.max(abs(step)), 1e-12))
            for scale in (1.0, 0.5, 0.25, 0.125):
                trial = q.copy()
                trial[:4] = np.clip(q[:4] + scale * step, _LIMITS[:4, 0], _LIMITS[:4, 1])
                trial_error = np.linalg.norm(target - _pose_and_axes(trial)[0])
                if trial_error < error - 1e-9:
                    q = trial
                    break
            else:
                break
    raise ValueError(f"No bounded solution within tolerance. Best residual {best_error * 1000:.2f} mm.")


def main():
    parser = argparse.ArgumentParser(description="Offline SO-101 base-frame gripper kinematics")
    sub = parser.add_subparsers(dest="operation", required=True)
    fk = sub.add_parser("fk", help="calculate the gripper XYZ from five URDF angles")
    fk.add_argument("degrees", nargs=5, type=float, help=", ".join(JOINTS))
    ik = sub.add_parser("ik", help="solve a base-frame XYZ goal in meters")
    ik.add_argument("xyz", nargs=3, type=float)
    ik.add_argument("--seed", type=float, nargs=5, default=(0, 0, 0, 0, 0), help=", ".join(JOINTS))
    args = parser.parse_args()
    try:
        if args.operation == "fk":
            xyz = forward(args.degrees)
        else:
            solution = inverse(args.xyz, args.seed)
            xyz = solution.xyz_m
            for joint, angle in zip(JOINTS, solution.joints_deg, strict=True):
                print(f"{joint} {angle:+.3f} deg")
            print(f"residual {solution.error_m * 1000:.3f} mm")
        print("base_link XYZ (m)", *(f"{v:.5f}" for v in xyz))
    except ValueError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
