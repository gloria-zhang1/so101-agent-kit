"""Interruptible Cartesian velocity control of two complete SO-101s in MuJoCo.

One owner calls command(), tick(), stop() and observe(). Rendering and state
queries do not advance time. Commands use world-frame millimeters per second:
+X toward station right, +Y ahead of the arms, +Z up. Jaw feedback is percent.
"""

from collections.abc import Mapping
import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

# The solver lives in the motion layer; these names stay importable from here.
from motion.dls import bounded_dls as _bounded_dls, consistent_bounds as _consistent_bounds
from sim_assets.scene import _camera, build_model
from sim_assets.mujoco_station import CAMERAS, JOINTS, SIDES


DROP_XY = np.array([0.0, .226])
TABLE_Z = -.010
MAX_SPEED_MM_S = 30
MAX_HORIZON_S = 6
MAX_TRAVEL_MM = 90
READY = np.radians([0, -65, 70, 15, 0, 24])

# Wrist rates in a command (from the private station's live_astra.py, unchanged).
WRIST_FIELDS = ("wrist_pitch_deg_s", "wrist_roll_deg_s")
MAX_WRIST_SPEED_DEG_S = 15.0
MAX_WRIST_TRAVEL_DEG = 30.0


def _number(value):
    return type(value) in (int, float) and abs(value) <= 1e6


def wrist_rates(hand, duration):
    """Optional rates in pitch/roll order. An omitted joint remains free for translation IK."""
    rates = []
    for name in WRIST_FIELDS:
        if name in hand and not _number(hand[name]):
            raise ValueError(f"{name} must be a finite number.")
        rates.append(hand.get(name))
    speed = math.hypot(*(r if r is not None else 0.0 for r in rates))
    if speed > MAX_WRIST_SPEED_DEG_S or speed * duration > MAX_WRIST_TRAVEL_DEG:
        raise ValueError("Combined wrist rotation exceeds 15 degrees/s or 30 degrees per command.")
    return tuple(rates)


def _books(world):
    """A representative layout with visible covers and free rigid bodies."""
    # The generic tabletop task uses the tower's downward-looking view, from
    # the same physical mount as the farther aimed card-inspection fixture.
    world.remove(world.find("camera[@name='tower']"))
    _camera(world, "tower", (0, -.059, .413), (0, .31, .04), 72)
    # These flat painted lines indicate the drop region without affecting contact.
    for i in (-1, 1):
        for x, y, sx, sy in ((i*.090, 0, .002, .059), (0, i*.059, .090, .002)):
            ET.SubElement(world, "geom", type="box", size=f"{sx} {sy} .0001",
                          pos=f"{DROP_XY[0]+x} {DROP_XY[1]+y} {TABLE_Z+.0001}",
                          rgba=".22 .50 .38 1", contype="0", conaffinity="0")
    for side, x, color in (("left", -.143, ".89 .87 .79 1"), ("right", .143, ".14 .63 .67 1")):
        for name, z, half_z, mass, shade in (
            (f"{side}_stack", TABLE_Z+.021, .021, .65, ".18 .23 .31 1"),
            (f"{side}_book", TABLE_Z+.042+.009, .009, .32, color),
        ):
            prop = ET.SubElement(world, "body", name=name, pos=f"{x} .355 {z}")
            ET.SubElement(prop, "freejoint", name=name)
            ET.SubElement(prop, "geom", type="box", size=f".080 .055 {half_z}",
                          mass=str(mass), rgba=shade, friction=".55 .004 .0002")
            if name.endswith("_book"):
                # Geometric cover art moves with the physical book.
                for j in range(3):
                    ET.SubElement(prop, "geom", type="box", size=".031 .002 .0001",
                                  pos=f"-.017 {-.015+j*.014} {half_z+.0001}",
                                  rgba=".17 .13 .24 1", contype="0", conaffinity="0", mass="0")


class LiveSim:
    def __init__(self, *, scene="demo"):
        """scene is "demo", or any object with build() -> (model, metadata), such as
        sim_assets.objects.SceneSpec."""
        self.scene_name = scene
        if hasattr(scene, "build"):
            self.model, self.scene_metadata = scene.build()
            self.scene_name = getattr(scene, "name", "custom")
        elif scene == "demo":
            self.model = build_model(objects=_books)
            self.scene_metadata = dict(drop_xy_m=DROP_XY.tolist(), drop_half_size_m=[.090,.059],
                                       table_z_m=TABLE_Z, book_half_sizes_m={s:[.080,.055,.009] for s in SIDES})
        else:
            raise ValueError("Choose the demo scene or give a scene with build().")
        self.data = mj.MjData(self.model)
        self._dt = self.model.opt.timestep
        self._carry = 0.0
        self._remaining = 0.0
        self._commands = {}
        self._renderer = None
        self._closed = False
        self._steps = 0
        self._joint, self._act, self._q, self._dof, self._site = {}, {}, {}, {}, {}
        self._tips = {}
        self._jaw_geoms = {}
        for side in SIDES:
            names = [f"{side}_{j}" for j in JOINTS]
            joints = np.array([self.model.joint(n).id for n in names])
            self._joint[side] = joints
            self._act[side] = np.array([self.model.actuator(n).id for n in names])
            self._q[side] = self.model.jnt_qposadr[joints]
            self._dof[side] = self.model.jnt_dofadr[joints[:5]]
            self._site[side] = self.model.site(f"{side}_gripperframe").id
            self._tips[side] = [self.model.geom(f"{side}_{jaw}_jaw_sph_tip1").id
                                for jaw in ("fixed", "moving")]
            for jaw, body_name in (("fixed", "gripper"), ("moving", "moving_jaw_so101_v1")):
                body_id = self.model.body(f"{side}_{body_name}").id
                for geom in np.flatnonzero(self.model.geom_bodyid == body_id):
                    if self.model.geom_group[geom] in (3, 4):
                        self._jaw_geoms[int(geom)] = side, jaw, body_id
            pose = np.array(self.scene_metadata.get("initial_q_rad", {}).get(side, READY), dtype=float)
            if side == "right" and scene == "demo":
                pose[0] = math.radians(8)
            self.data.qpos[self._q[side]] = pose
            self.data.ctrl[self._act[side]] = pose
        self._jac = np.zeros((3, self.model.nv))
        mj.mj_forward(self.model, self.data)
        self.tick(.15)

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("The live simulation is closed.")

    def close(self):
        if not self._closed:
            self.stop()
            if self._renderer is not None:
                self._renderer.close()
            self._closed = True

    @staticmethod
    def _finite_scalar(value):
        return type(value) in (int, float) and math.isfinite(value)

    def command(self, commands, horizon_s):
        """Replace the current command. Unspecified hands hold their positions."""
        self._check_open()
        if not self._finite_scalar(horizon_s) or not 0 < horizon_s <= MAX_HORIZON_S:
            raise ValueError("A command must expire within six seconds.")
        if not isinstance(commands, Mapping) or not commands or set(commands)-set(SIDES):
            raise ValueError("Choose one or both hands.")
        checked = {}
        for side, action in commands.items():
            if (not isinstance(action, Mapping)
                    or not {"velocity_mm_s", "grip"} <= set(action) <= {"velocity_mm_s", "grip", *WRIST_FIELDS}):
                raise ValueError("Each hand needs velocity_mm_s and grip, with optional pitch and roll rates.")
            velocity, grip = action["velocity_mm_s"], action["grip"]
            if (not isinstance(velocity, (list, tuple)) or len(velocity) != 3
                    or not all(self._finite_scalar(v) for v in velocity)
                    or grip not in ("open", "close", "hold")):
                raise ValueError("Supply a finite XYZ velocity and open, close, or hold.")
            speed = math.hypot(*velocity)
            if speed > MAX_SPEED_MM_S or speed * horizon_s > MAX_TRAVEL_MM:
                raise ValueError("Hand motion exceeds the 30 mm/s or 90 mm command limit.")
            checked[side] = np.asarray(velocity)/1000, grip, wrist_rates(action, horizon_s)
        # Validate both sides before replacing either side's action.
        self.stop()
        self._commands = checked
        self._remaining = float(horizon_s)

    def stop(self):
        self._check_open()
        self._commands = {}
        self._remaining = 0.0
        for side in SIDES:
            # Brake the arm at measured state. Keep the last bounded jaw setpoint
            # so cancelling a translation does not release an existing grasp.
            self.data.ctrl[self._act[side][:5]] = self.data.qpos[self._q[side][:5]]

    def _servo(self, side, velocity, grip, angular, dt):
        q = self.data.qpos[self._q[side]]
        ctrl = self.data.ctrl[self._act[side]].copy()
        mj.mj_jacSite(self.model, self.data, self._jac, None, self._site[side])
        jac = self._jac[:, self._dof[side]]
        limits = self.model.jnt_range[self._joint[side]]
        lead = np.radians([3,3,3,3,3,4])
        max_rate = math.radians(42)
        lower = np.maximum(-max_rate, (np.maximum(limits[:5, 0], q[:5]-lead[:5])-ctrl[:5])/dt)
        upper = np.minimum(max_rate, (np.minimum(limits[:5, 1], q[:5]+lead[:5])-ctrl[:5])/dt)
        lower, upper = _consistent_bounds(lower, upper)
        qdot = np.zeros(5)
        free = [0, 1, 2]
        for joint, rate in enumerate(angular, start=3):
            if rate is None:
                free.append(joint)
            else:
                # Compensate only for wrist rotation that can actually be
                # commanded under the same range, speed and lead bounds.
                qdot[joint] = np.clip(math.radians(rate), lower[joint], upper[joint])
        movable = jac[:, free]
        # First account for the requested wrist rotation's velocity at the tool point.
        residual = velocity - jac @ qdot
        qdot[free] = _bounded_dls(movable, residual, lower[free], upper[free])
        ctrl[:5] += qdot * dt
        ctrl[5] += {"open": 1., "close": -1., "hold": 0.}[grip] * math.radians(42) * dt
        # Bound reference lead if a link or jaw encounters resistance.
        ctrl = np.clip(ctrl, q-lead, q+lead)
        self.data.ctrl[self._act[side]] = np.clip(ctrl, limits[:,0], limits[:,1])

    def tick(self, dt_s):
        self._check_open()
        if not self._finite_scalar(dt_s) or not 0 <= dt_s <= 6:
            raise ValueError("A tick duration must be finite and between 0 and 6 seconds.")
        self._carry += dt_s
        steps = int((self._carry + 1e-12) / self._dt)
        self._carry = max(0., self._carry - steps * self._dt)
        for _ in range(steps):
            if self._remaining:
                dt = min(self._remaining, self._dt)
                for side, (velocity, grip, angular) in self._commands.items():
                    self._servo(side, velocity, grip, angular, dt)
                self._remaining = max(0., self._remaining - dt)
                if self._remaining < 1e-12:
                    self._remaining = 0.
                    self._commands = {}
            mj.mj_step(self.model, self.data)
            self._steps += 1
        # Sync camera/site transforms with the just-integrated qpos.
        if steps:
            mj.mj_forward(self.model, self.data)

    def _joints(self):
        result = {}
        for side in SIDES:
            q = self.data.qpos[self._q[side]]
            feedback = np.degrees(q)
            lo, hi = self.model.jnt_range[self._joint[side][-1]]
            feedback[5] = np.clip((q[5] - lo) * 100 / (hi-lo), 0, 100)
            result[side] = dict(zip(JOINTS, feedback.tolist(), strict=True))
        return result

    def _jaw_contact(self, geom, other, contact_xyz):
        info = self._jaw_geoms.get(geom)
        if info is None:
            return None
        side, jaw, body = info
        other_body = self.model.geom_bodyid[other]
        if self.model.body_rootid[body] == self.model.body_rootid[other_body]:
            return None
        # The CAD collision meshes include portions of the housing and hinge.
        # Count contacts along the finger itself, excluding these proximal parts.
        local = self.data.xmat[body].reshape(3, 3).T @ (contact_xyz - self.data.xpos[body])
        distal = local[2] < -.045 if jaw == "fixed" else local[1] < -.035
        return (side, jaw) if distal else None

    def _gripper_feedback(self):
        result = {}
        for side in SIDES:
            fixed, moving = self._tips[side]
            opening = self.data.geom_xpos[moving] - self.data.geom_xpos[fixed]
            distance = np.linalg.norm(opening)
            radii = self.model.geom_size[[fixed, moving], 0].sum()
            camera = self.data.camera(f"{side}_wrist").xmat.reshape(3, 3)
            gripper = self.data.body(f"{side}_gripper").xmat.reshape(3, 3)
            result[side] = {
                "tip_gap_mm": round(1000 * max(0., distance - radii), 2),
                "opening_axis_world": (opening/max(distance,1e-9)).round(4).tolist(),
                "tip_midpoint_world_m": ((self.data.geom_xpos[moving]+self.data.geom_xpos[fixed])/2).round(5).tolist(),
                "fixed_jaw_contact": False,
                "moving_jaw_contact": False,
                "tool_forward_world": (-gripper[:, 2]).round(4).tolist(),
                "image_right_world": camera[:, 0].round(4).tolist(),
                "image_down_world": (-camera[:, 1]).round(4).tolist(),
                "camera_forward_world": (-camera[:, 2]).round(4).tolist(),
            }
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            if contact.efc_address < 0 or contact.dist > 0:
                continue
            a, b = contact.geom
            for geom, other in ((a, b), (b, a)):
                hit = self._jaw_contact(geom, other, contact.pos)
                if hit is not None:
                    mj.mj_contactForce(self.model, self.data, index, force)
                    if force[0] > .02:
                        side, jaw = hit
                        result[side][f"{jaw}_jaw_contact"] = True
        return result

    def diagnostics(self):
        """Simulator feedback. The gap is the distance between distal tip-sphere surfaces.

        A contact flag means that the corresponding finger carries over 0.02 N
        from outside its own arm, at this instant. Two flags can come from two
        different objects. Directions are world-frame unit vectors.
        """
        self._check_open()
        return dict(sim_time_s=float(self.data.time), physics_steps=self._steps,
                    active=bool(self._remaining), remaining_s=self._remaining, joints=self._joints(),
                    grippers=self._gripper_feedback(),
                    tool_xyz_m={side:self.data.site_xpos[self._site[side]].tolist() for side in SIDES})

    def ground_truth(self):
        """Local grader data. Omit this from planner inputs."""
        self._check_open()
        if "drop_xy_m" not in self.scene_metadata:
            raise RuntimeError("ground_truth() covers the demo and measured book scenes; "
                               "score SceneSpec scenes with the eval layer instead.")
        books, placed, placement_details = {}, {}, {}
        drop_xy = np.array(self.scene_metadata["drop_xy_m"])
        drop_half = np.array(self.scene_metadata["drop_half_size_m"])
        table_z = self.scene_metadata["table_z_m"]
        for side in SIDES:
            name = f"{side}_book"
            body = self.data.body(name)
            rot = body.xmat.reshape(3, 3)
            half_size = np.array(self.scene_metadata["book_half_sizes_m"][side])
            extent_xy = abs(rot[:2]) @ half_size
            inside = np.all(abs(body.xpos[:2] - drop_xy) + extent_xy <= drop_half)
            stable = np.linalg.norm(self.data.joint(name).qvel) < .01
            flat_on_table = abs(body.xpos[2] - table_z - half_size[2]) < .004 and rot[2,2] > .98
            table_support = False
            released = True
            for contact in self.data.contact:
                a,b = self.model.geom_bodyid[contact.geom]
                if body.id in (a,b):
                    other = b if a == body.id else a
                    if self.model.geom("table").id in contact.geom:
                        table_support = True
                    elif other != 0:
                        released = False
            placed[side] = bool(inside and stable and flat_on_table and table_support and released)
            placement_details[side] = {
                "entire_outline_inside": bool(inside), "stable": bool(stable),
                "flat_on_table": bool(flat_on_table), "table_support": bool(table_support),
                "released": bool(released),
                "center_offset_mm": (1000 * (body.xpos[:2] - drop_xy)).tolist(),
                "outline_margin_mm": (1000 * (drop_half - abs(body.xpos[:2] - drop_xy) - extent_xy)).tolist(),
            }
            books[side] = body.xpos.tolist()
        return dict(sim_time_s=float(self.data.time), drop_xy_m=drop_xy.tolist(), table_z_m=table_z, books=books, placed=placed,
                    placement_details=placement_details,
                    stacks={side:self.data.body(f"{side}_stack").xpos.tolist() for side in SIDES})

    def _render(self, camera):
        self._check_open()
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=400, width=640)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()[:,:,::-1].copy()

    def render_overview(self):
        return self._render("overview")

    def observe(self):
        return {name:self._render(name) for name in CAMERAS}, self._joints()
