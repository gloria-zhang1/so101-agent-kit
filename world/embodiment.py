"""The robot's description of its own body, for the run-time model.

embodiment_card(model) reads the MuJoCo model and returns a JSON-ready dict:
where each hand's base and shoulder are, joint ranges, how far the jaw opens,
where the fingertips are relative to the gripperframe site, the motion caps the
command layer enforces, a payload estimate, and plain-language notes. Pass a
ReachMap to add a short reach summary per hand.

Everything here is measured from the simulation model. Numbers that are
estimates say so with "source": "sim estimate".
"""

import math

import mujoco as mj
import numpy as np

from harness.contracts import FRAME, HANDS, to_mm
from sim_assets.live_sim import MAX_WRIST_SPEED_DEG_S, MAX_WRIST_TRAVEL_DEG
from sim_assets.live_sim import MAX_HORIZON_S, MAX_SPEED_MM_S, MAX_TRAVEL_MM, READY
from motion.arm_index import ArmIndex
from sim_assets.mujoco_station import JOINTS
from world.reach_map import table_top_m

try:    # the skills workstream owns motion/hand_surfaces.py; until it is merged the card lists none
    from motion.hand_surfaces import describe_surfaces
except ImportError:
    describe_surfaces = None


ARM_JOINTS = JOINTS[:5]
WORK_HEIGHT_M = .20          # payload poses: fingertips up to this far above the table
WORK_POINTING_DOWN = .70     # and fingers pointing at least this much downward (cosine)
# Past this jaw angle the moving finger swings sideways, so a grasp from above
# should not count on more opening than the gap here (measured in the skills work).
USABLE_JAW_DEG = 50.


def _round(values, digits=1):
    return [round(float(v), digits) for v in values]


def _gripper_axes(arm, data):
    """Forward (along the fingers), across (toward the moving jaw) and sideways unit vectors."""
    rot = data.xmat[arm.gripper_body].reshape(3, 3)
    forward = -rot[:, 2]
    fixed, moving = arm.tip_geoms
    across = data.geom_xpos[moving]-data.geom_xpos[fixed]
    across -= forward*(across @ forward)
    across /= np.linalg.norm(across)
    return forward, across, np.cross(forward, across)


def _fingertip_offsets(model, arm):
    """Site-to-fingertip-midpoint offsets in gripper axes, at three jaw openings."""
    data = mj.MjData(model)
    data.qpos[arm.qpos] = READY
    mj.mj_kinematics(model, data)
    axes = _gripper_axes(arm, data)     # taken at the ready opening, fixed in the gripper
    local = [data.xmat[arm.gripper_body].reshape(3, 3).T @ a for a in axes]
    offsets = {}
    for name, jaw in (("closed", arm.limits[5, 0]), ("ready", READY[5]), ("open", arm.limits[5, 1])):
        data.qpos[arm.qpos[5]] = jaw
        mj.mj_kinematics(model, data)
        rot = data.xmat[arm.gripper_body].reshape(3, 3)
        delta = arm.tip_mid(data)-arm.site_xyz(data)
        forward, across, sideways = (rot @ a for a in local)
        offsets[name] = dict(gap_mm=round(1000*arm.tip_gap(data), 1),
                             forward_mm=round(1000*float(delta @ forward), 1),
                             toward_moving_jaw_mm=round(1000*float(delta @ across), 1),
                             sideways_mm=round(1000*float(delta @ sideways), 1))
    return offsets


def _squeeze(model, arm):
    """Fingertip squeeze force (N) at the jaw actuator's force limit, and the jaw pad friction."""
    data = mj.MjData(model)
    data.qpos[arm.qpos] = READY
    mj.mj_kinematics(model, data)
    hinge = arm.joints[5]
    tip = data.geom_xpos[arm.tip_geoms[1]]
    lever = float(np.linalg.norm(np.cross(tip-data.xanchor[hinge], data.xaxis[hinge])))
    torque = float(np.abs(model.actuator_forcerange[arm.actuators[5]]).min()*model.actuator_gear[arm.actuators[5], 0])
    friction = float(min(model.geom_friction[g, 0] for g in arm.tip_geoms))
    return torque/lever, friction, lever


def _lift_limits(model, arm, rng, count):
    """Heaviest load (kg) at the fingertips that every arm joint can hold, per working pose.

    A working pose has the fingertips over the table, at most WORK_HEIGHT_M
    above it, with the fingers pointing mostly down. Holding torque is gravity
    on the arm itself plus the load, against each actuator's force limit.
    """
    data = mj.MjData(model)
    gravity = float(abs(model.opt.gravity[2]))
    limit = np.abs(model.actuator_forcerange[arm.actuators[:5]]).min(axis=1)*model.actuator_gear[arm.actuators[:5], 0]
    table = table_top_m(model)
    jac = np.zeros((3, model.nv))
    lo, hi = arm.limits[:5, 0], arm.limits[:5, 1]
    masses = []
    for q in rng.uniform(lo, hi, (count, 5)):
        data.qpos[arm.qpos[:5]] = q
        data.qpos[arm.qpos[5]] = READY[5]
        mj.mj_forward(model, data)
        tip = arm.tip_mid(data)
        if not (table < tip[2] < table+WORK_HEIGHT_M and arm.tool_forward(data)[2] < -WORK_POINTING_DOWN):
            continue
        mj.mj_jac(model, data, jac, None, tip, arm.gripper_body)
        hold = data.qfrc_bias[arm.arm_dofs]            # torque that holds the empty arm still
        per_kg = gravity*jac[2, arm.arm_dofs]          # extra torque per kg hanging at the tips
        best = math.inf
        for a, b, cap in zip(hold, per_kg, limit):
            if abs(a) > cap:
                best = 0.
            elif b > 1e-9:
                best = min(best, (cap-a)/b)
            elif b < -1e-9:
                best = min(best, (cap+a)/-b)
        masses.append(best)
    return np.array(masses)


def _payload(model, arm, seed, count):
    rng = np.random.default_rng([seed, HANDS.index(arm.hand)])
    lift = _lift_limits(model, arm, rng, count)
    squeeze_n, friction, lever = _squeeze(model, arm)
    gravity = float(abs(model.opt.gravity[2]))
    grip = 2*friction*squeeze_n/gravity
    typical = float(np.percentile(lift, 10)) if len(lift) else 0.
    return dict(
        kg=round(min(typical, grip), 2),
        lift_limited_kg=round(typical, 2),
        lift_limited_worst_kg=round(float(lift.min()), 2) if len(lift) else 0.,
        lift_limited_median_kg=round(float(np.median(lift)), 2) if len(lift) else 0.,
        grip_limited_kg=round(grip, 2),
        squeeze_n=round(squeeze_n, 1),
        jaw_pad_friction=round(friction, 2),
        poses=int(len(lift)),
        how=(f"kg is the smaller of two limits. Lift: the load at the fingertips that all joints can hold "
             f"in 90% of {len(lift)} sampled poses with the fingertips up to {1000*WORK_HEIGHT_M:.0f} mm above "
             f"the table and the fingers pointing down. Grip: two jaw pads with friction {friction:g} squeezing "
             f"at {squeeze_n:.0f} N ({lever*1000:.0f} mm lever). Real arms will differ."),
        source="sim estimate",
    )


def _tip_gap_at(model, arm, jaw_rad):
    """Fingertip gap (metres) with the jaw joint at jaw_rad."""
    data = mj.MjData(model)
    data.qpos[arm.qpos[5]] = jaw_rad
    mj.mj_kinematics(model, data)
    return arm.tip_gap(data)


def embodiment_card(model, reach_map=None, *, payload_poses=4000, seed=0):
    """A JSON-ready description of both hands, built from the MuJoCo model."""
    data = mj.MjData(model)
    for hand in HANDS:
        data.qpos[ArmIndex(model, hand).qpos] = READY
    mj.mj_kinematics(model, data)
    hands = {}
    for hand in HANDS:
        arm = ArmIndex(model, hand)
        closed, opened = arm.jaw_gap_limits()
        pan = arm.joints[0]
        hands[hand] = dict(
            base_mm=to_mm(data.xpos[arm.root_body]),
            shoulder_pan_axis_mm=to_mm(data.xanchor[pan]),
            joint_ranges_deg={name: _round(np.degrees(arm.limits[k]))
                              for k, name in enumerate(JOINTS)},
            jaw_gap_mm=dict(closed=round(1000*float(closed), 1), open=round(1000*float(opened), 1),
                            usable_from_above=round(1000*float(_tip_gap_at(model, arm, math.radians(USABLE_JAW_DEG))), 1),
                            usable_jaw_deg=USABLE_JAW_DEG),
            site_to_fingertips=_fingertip_offsets(model, arm),
            contact_surfaces=describe_surfaces(model, hand) if describe_surfaces is not None else [],
            payload=_payload(model, arm, seed, payload_poses),
        )
        if reach_map is not None:
            hands[hand]["reach"] = reach_map.summary(hand, pan_axis_mm=hands[hand]["shoulder_pan_axis_mm"])
    first = hands[HANDS[0]]
    card = dict(
        frame=FRAME,
        units=dict(length="mm", angle="deg", mass="kg", force="N"),
        table_top_z_mm=round(1000*table_top_m(model), 1),
        hands=hands,
        motion_limits=dict(
            max_speed_mm_s=MAX_SPEED_MM_S,
            max_travel_mm_per_command=MAX_TRAVEL_MM,
            max_command_s=MAX_HORIZON_S,
            max_wrist_speed_deg_s=MAX_WRIST_SPEED_DEG_S,
            max_wrist_travel_deg_per_command=MAX_WRIST_TRAVEL_DEG,
        ),
        notes=_notes(first, reach_map),
        source="sim estimate (MuJoCo model of the station)",
    )
    return card


def _notes(hand, reach_map):
    jaw = hand["jaw_gap_mm"]
    ready = hand["site_to_fingertips"]["ready"]
    roll_lo, roll_hi = hand["joint_ranges_deg"]["wrist_roll"]
    roll_gap = 360-(roll_hi-roll_lo)
    notes = [
        "Each arm has five joints and a jaw. The fingers can point only within the arm's own vertical "
        "plane, the plane through its shoulder's vertical pan axis and the hand. So the hand can come "
        "straight down onto any point it reaches, or tilt toward or away from its own shoulder, but it "
        "cannot point sideways across that plane.",
        "Wrist roll turns the jaw about the finger axis. Pointing straight down, the jaw can close "
        "across any horizontal direction.",
        f"Wrist roll runs from about {roll_lo:.0f} to +{roll_hi:.0f} degrees. That leaves a "
        f"{roll_gap:.0f} degree gap around {(roll_lo+roll_hi+360)/2:.0f} degrees, so the fixed jaw's flat "
        "back cannot face straight away from the robot. The real arms do not accept wrist-roll "
        "commands yet (see capabilities).",
        f"The fingertips open from {jaw['closed']:.0f} mm to {jaw['open']:.0f} mm apart, but a grasp "
        f"from above can use only about {jaw['usable_from_above']:.0f} mm, the gap at a "
        f"{jaw['usable_jaw_deg']:.0f} degree jaw angle. Past that the moving finger swings sideways.",
        "The fixed jaw's back is a flat face about 57 x 20 mm, opposite the jaw-opening direction, "
        "usable as a paddle or palm. Near the wrist the jaw thickens about 19 mm past that face, so a "
        "palm press needs the hand tilted about 25 degrees with the fingertip end lowest "
        "(see contact_surfaces).",
        "The wrist camera rolls with the hand, so its image rotates with wrist roll.",
        f"Positions are of the gripperframe site. At the ready opening ({ready['gap_mm']:.0f} mm) the "
        f"fingertip midpoint is {ready['forward_mm']:.0f} mm further along the fingers; when the jaw "
        "closes it shifts toward the fixed jaw (see site_to_fingertips).",
        f"Each motion command moves a hand at most {MAX_SPEED_MM_S} mm/s and {MAX_TRAVEL_MM} mm, lasts "
        f"at most {MAX_HORIZON_S} s, and turns the wrist at most {MAX_WRIST_SPEED_DEG_S:g} deg/s and "
        f"{MAX_WRIST_TRAVEL_DEG:g} deg.",
        "Payload is a simulation estimate, not a measurement of the real arms.",
    ]
    if reach_map is not None:
        notes.append("Reach comes from a map computed with the other arm folded at rest. If the other arm "
                     "is out over the table, the arms can collide near the middle.")
    return notes
