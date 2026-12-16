"""Two-actuator-chain MuJoCo backend for the SO-101 camera inspection task."""

from collections.abc import Callable
import math

import mujoco
import numpy as np

from sim_assets.scene import build_model


SIDES = ("left", "right")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CAMERAS = ("tower", "left_wrist", "right_wrist")
# These model-space poses stay inside the nominal joint ranges. Real arms use
# the measured rest position and verified station procedures in station_hardware.
FOLDED = np.radians([0, -95, 90, 65, 0, 20])
RAISED = np.radians([0, -20, -45, 20, 0, 20])


class MujocoStation:
    """CPU rigid-body dynamics and offscreen views from the simulated cameras."""

    def __init__(self, moving_target: bool = True):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        self.active_side = None
        self._renderer = None
        self._closed = False
        self._disturb_next_aim = moving_target
        self._callback = None
        self._steps = 0
        self._sample_period = 0.0
        self._next_sample = 0.0
        self._dt = self.model.opt.timestep
        self._qaddr, self._act = {}, {}
        self._jaw_limits = {}
        for side in SIDES:
            names = [f"{side}_{joint}" for joint in JOINTS]
            self._qaddr[side] = self.model.jnt_qposadr[[self.model.joint(name).id for name in names]]
            self._act[side] = np.array([self.model.actuator(name).id for name in names])
            self._jaw_limits[side] = self.model.joint(names[-1]).range.copy()
            # Initialization is the only point at which joint positions are set
            # directly. All subsequent arm motion goes through actuator targets.
            self.data.qpos[self._qaddr[side]] = FOLDED
            self.data.ctrl[self._act[side]] = FOLDED
        self._target = int(self.model.body("target").mocapid[0])
        if self._target < 0:
            raise ValueError("The station target must be a mocap body.")
        self._target_home = self.data.mocap_pos[self._target].copy()
        self._contact_steps = {"self": 0, "between_arms": 0, "workcell": 0}
        self._geom_owners = []
        self._geom_labels = []
        for geom_id, body_id in enumerate(self.model.geom_bodyid):
            body = self.model.body(int(body_id)).name
            self._geom_owners.append(next((s for s in SIDES if body.startswith(f"{s}_")), None))
            self._geom_labels.append(self.model.geom(geom_id).name or body)
        mujoco.mj_forward(self.model, self.data)
        self._step(round(0.3 / self._dt))

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("The MuJoCo station is closed.")

    def _step(self, count):
        """Integrate dynamics and service recording at fixed simulation times."""
        for _ in range(count):
            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            if self.data.ncon:
                self._check_contacts()
            if self._callback is not None and self.data.time >= self._next_sample - 0.5 * self._dt:
                self._sample_frame()
                self._next_sample += self._sample_period

    def _check_contacts(self):
        kinds = set()
        for contact in self.data.contact:
            if contact.dist > 0:
                continue
            a, b = contact.geom
            owner_a, owner_b = self._geom_owners[a], self._geom_owners[b]
            if owner_a is None and owner_b is None:
                continue
            if owner_a == owner_b:
                kinds.add("self")
                continue
            kind = "workcell" if None in (owner_a, owner_b) else "between_arms"
            self._contact_steps[kind] += 1
            raise RuntimeError(f"Unplanned simulated contact: {self._geom_labels[a]} / {self._geom_labels[b]}.")
        for kind in kinds:
            self._contact_steps[kind] += 1

    def _render(self, name):
        self._check_open()
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=400, width=640)
        self._renderer.update_scene(self.data, camera=name)
        # MuJoCo returns RGB, while the station protocol and OpenCV use BGR.
        return self._renderer.render()[:, :, ::-1].copy()

    def render_overview(self):
        return self._render("overview")

    def _sample_frame(self):
        frames = {name: self._render(name) for name in ("overview", *CAMERAS)}
        self._callback(float(self.data.time), frames)

    def set_frame_callback(self, callback: Callable | None, fps: float = 12):
        """Stream independent BGR images of all four views on simulated time."""
        self._check_open()
        if not math.isfinite(fps) or not 1 <= fps <= min(120, 1 / self._dt):
            raise ValueError("The recording frame rate must be between 1 and 120 fps.")
        self._callback = callback
        if callback is not None:
            self._sample_period = 1 / fps
            self._next_sample = self.data.time + self._sample_period
            self._sample_frame()

    def _positions(self, side, radians):
        values = np.degrees(radians).tolist()
        # LeRobot uses degrees for the body and percent of the configured
        # travel for the gripper. Use the XML jaw limits for the model.
        low, high = self._jaw_limits[side]
        values[-1] = float(np.clip((radians[-1] - low) / (high - low) * 100, 0, 100))
        return dict(zip(JOINTS, values, strict=True))

    def diagnostics(self):
        return {
            "engine": f"MuJoCo {mujoco.__version__}",
            "sim_time_s": float(self.data.time),
            "timestep_s": float(self._dt),
            "physics_steps": self._steps,
            "contact_steps": dict(self._contact_steps),
            "joints": {side: self._positions(side, self.data.qpos[self._qaddr[side]]) for side in SIDES},
            "actuator_targets": {side: self._positions(side, self.data.ctrl[self._act[side]]) for side in SIDES},
        }

    def observe(self):
        self._check_open()
        self._step(max(1, round(0.03 / self._dt)))
        frames = {name: self._render(name) for name in CAMERAS}
        return frames, self.diagnostics()["joints"]

    def _drive(self, side, goal):
        actuators = self._act[side]
        initial = self.data.ctrl[actuators].copy()
        diff = goal - initial
        # Cubic interpolation reaches 1.5x mean speed. Cap peak setpoint
        # speed at 50 degrees/s and allow the position actuators to settle.
        duration = max(0.08, 1.5 * np.max(np.abs(diff)) / math.radians(50))
        nsteps = math.ceil(duration / self._dt)
        interval = max(1, round(0.02 / self._dt))
        done = 0
        while done < nsteps:
            batch = min(interval, nsteps - done)
            done += batch
            fraction = done / nsteps
            self.data.ctrl[actuators] = initial + diff * (fraction**2 * (3 - 2 * fraction))
            self._step(batch)
        self._step(max(1, round(0.30 / self._dt)))
        errors = abs(np.degrees(self.data.qpos[self._qaddr[side]] - goal))
        if not np.isfinite(errors).all() or max(errors) > 5:
            joint = JOINTS[int(np.argmax(errors))]
            raise RuntimeError(f"{side} {joint} failed to track its simulated goal ({max(errors):.1f}° error).")

    def raise_hand(self, side):
        self._check_open()
        if side not in SIDES or self.active_side is not None:
            raise ValueError("Raise requires a folded station and a valid hand.")
        self._drive(side, RAISED)
        self.active_side = side

    def aim(self, side, delta_deg):
        self._check_open()
        if side not in SIDES or side != self.active_side:
            raise ValueError("Aim requires the selected hand to be raised.")
        if not math.isfinite(delta_deg) or abs(delta_deg) > 5:
            raise ValueError("Pan corrections are limited to five degrees.")
        goal = self.data.ctrl[self._act[side]].copy()
        goal[0] += math.radians(delta_deg)
        if abs(goal[0]) > math.radians(25) + 1e-12:
            raise ValueError("Requested pan lies outside the forward sector.")
        self._drive(side, goal)
        if self._disturb_next_aim and delta_deg != 0:
            self.set_target(-0.165)

    def set_target(self, x_m):
        """Place the moving inspection card at the supplied world X in meters."""
        self._check_open()
        if x_m is not None and not math.isfinite(x_m):
            raise ValueError("The target coordinate must be finite.")
        self.data.mocap_pos[self._target] = self._target_home
        if x_m is None:
            self.data.mocap_pos[self._target, 2] = -2
        else:
            self.data.mocap_pos[self._target, 0] = x_m
        self._disturb_next_aim = False
        mujoco.mj_forward(self.model, self.data)

    def end_turn(self):
        self._check_open()
        if self.active_side is not None:
            self._drive(self.active_side, FOLDED)
            self.active_side = None

    def close(self):
        if not self._closed:
            self._callback = None
            if self._renderer is not None:
                self._renderer.close()
            self._closed = True
