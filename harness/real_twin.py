"""The station twin behind the real-arm bench.

Gives motion.real_arm the same robot interface as LeRobot (bus reads and writes, send_action with
LeRobot's goal cap), a simulated clock, rendered tower and wrist cameras, and state saved between
commands, so a batch can stop and the next one carries on, as with the real arms.

Use it to rehearse a batch before running it on the arms, and to test skills without hardware:

  .venv/bin/python -m harness.real_bench --twin look
  .venv/bin/python -m harness.real_bench --twin run --calls '[...]'
  .venv/bin/python -m harness.real_bench --twin truth     # grading only: true object poses
"""
from __future__ import annotations

import hashlib
import json
import time
import types
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from motion import real_arm
from sim_assets.twin import build_twin_model

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE = ROOT / "eval" / "real_scenes" / "desk.json"
STATE_DIR = ROOT / "runs" / "real" / "twin"
HANDS = ("left", "right")
ALL = real_arm.ALL
# arm_wave.py's folded and raised poses (that module needs LeRobot, which this environment lacks).
FOLDED = {"shoulder_lift": -106.0, "elbow_flex": 96.0, "wrist_flex": 75.0}
FOLDED_WINDOW = {"shoulder_lift": 15.0, "elbow_flex": 15.0, "wrist_flex": 30.0}
RAISED = {"shoulder_lift": -20.0, "elbow_flex": -45.0, "wrist_flex": 20.0}
# STS3215 at 12 V, nominal stall torque and stall current (twin estimate; idle draw is a guess).
STALL_NM, STALL_MA, IDLE_MA = 2.94, 2700.0, 20.0


def jaw_rad(g):
    return np.radians(-10.0 + 1.1 * float(g))


def jaw_reading(rad):
    return (np.degrees(rad) + 10.0) / 1.1


TRACK_FILE = "track.jsonl"   # the trial record, in the twin's state folder
TRACK_EVERY_S = 0.05


class Twin:
    """One simulated station, loaded from and saved to state_dir."""

    def __init__(self, scene=None, *, state_dir=STATE_DIR, fresh=False):
        self.scene_path = Path(scene) if scene else DEFAULT_SCENE
        self.scene = json.loads(self.scene_path.read_text())
        self.model, self.meta = build_twin_model(self.scene["objects"])
        self.things = [o for o in self.scene["objects"] if o.get("shape") != "sheet"]   # a lying sheet is no body
        self.data = mj.MjData(self.model)
        self.state_dir = Path(state_dir)
        self.world_from_board = np.array(self.meta["world_from_board_m"])
        self.qadr, self.act = {}, {}
        for hand in HANDS:
            names = [f"{hand}_{j}" for j in ALL]
            self.qadr[hand] = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in names])
            self.act[hand] = np.array([self.model.actuator(n).id for n in names])
        self.torque = {hand: False for hand in HANDS}
        # The servos' RAM Torque_Limit (per mille of maximum torque), as on the real arms: arm joints 1000, jaw 500.
        # A limit scales that actuator's force range; it is not saved between commands (the real arm's
        # RealArm.__enter__ puts the saved maximum back anyway).
        self.max_torque = {j: 500 if j == "gripper" else 1000 for j in ALL}
        self.torque_limit = {hand: dict(self.max_torque) for hand in HANDS}
        self._force_range = self.model.actuator_forcerange.copy()
        self._renderer = None
        self._track, self._next_track = [], 0.0
        self._labels = self._contact_labels()
        # The saved state belongs to the scene's objects (a changed note or layout in the file keeps it).
        key = hashlib.sha1(json.dumps(self.scene["objects"], sort_keys=True).encode()).hexdigest()[:12]
        saved = self.state_dir / "twin.npz"
        meta = self.state_dir / "twin.json"
        if not fresh and saved.exists() and meta.exists() and json.loads(meta.read_text()).get("scene_key") == key:
            arrays = np.load(saved)
            self.data.qpos[:] = arrays["qpos"]
            self.data.qvel[:] = arrays["qvel"]
            self.data.ctrl[:] = arrays["ctrl"]
            self.data.time = float(arrays["time"])
            self.torque = json.loads(meta.read_text())["torque"]
            mj.mj_forward(self.model, self.data)
        else:
            for hand in HANDS:
                folded = {"shoulder_pan": 0.0, "wrist_roll": 0.0, "gripper": 3.0, **FOLDED}
                self.data.qpos[self.qadr[hand]] = self._to_rad(folded)
                self.data.ctrl[self.act[hand]] = self._to_rad(folded)
            mj.mj_forward(self.model, self.data)
            self.step(1.0)
            if fresh:
                for path in self.state_dir.glob("*.json"):
                    path.unlink()
                (self.state_dir / TRACK_FILE).unlink(missing_ok=True)
        self.scene_key = key

    @staticmethod
    def _to_rad(values):
        return np.array([jaw_rad(values[j]) if j == "gripper" else np.radians(values[j]) for j in ALL])

    def save(self):
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if self._track:
            with open(self.state_dir / TRACK_FILE, "a") as f:
                f.writelines(json.dumps(row) + "\n" for row in self._track)
            self._track = []
        np.savez(self.state_dir / "twin.npz", qpos=self.data.qpos, qvel=self.data.qvel, ctrl=self.data.ctrl,
                 time=self.data.time)
        (self.state_dir / "twin.json").write_text(json.dumps(dict(scene_key=self.scene_key, torque=self.torque,
                                                                  scene=str(self.scene_path))))

    def step(self, seconds):
        for _ in range(max(1, round(seconds / self.model.opt.timestep))):
            mj.mj_step(self.model, self.data)
            if self.data.time >= self._next_track:
                self._record()
                self._next_track = float(self.data.time) + TRACK_EVERY_S

    # -- the trial record (grading only): poses and contacts through the whole trial ------------------
    def _contact_labels(self):
        """Body id -> what it is for the record: a scene object's id (its parts and lid included), or the hand."""
        labels = {}
        ids = {spec["id"] for spec in self.things}
        for b in range(self.model.nbody):
            name = self.model.body(b).name
            root = self.model.body(self.model.body_rootid[b]).name
            if root in ids:
                labels[b] = root
            elif name.startswith(tuple(f"{hand}_" for hand in HANDS)):
                labels[b] = name.split("_")[0]
        return labels

    def _label(self, geom):
        name = self.model.geom(geom).name
        if name in ("table", "tower_pole"):
            return "table" if name == "table" else "tower"
        return self._labels.get(int(self.model.geom_bodyid[geom]))

    def _record(self):
        """One line of the trial record: each object's board x, y (mm), height (mm), its z and x axes, a case's
        lid angle (rad); and what each object touches (table, left, right, tower, other objects)."""
        objects = {}
        for spec in self.things:
            body = self.data.body(spec["id"])
            m = body.xmat.reshape(3, 3)
            row = [*np.round(self.board_mm(body.xpos)[:2], 1).tolist(), round(float(body.xpos[2] * 1000), 1),
                   *np.round(m[:, 2], 3).tolist(), *np.round(m[:, 0], 3).tolist()]
            if spec.get("shape") == "case":
                row.append(round(float(self.data.joint(f"{spec['id']}_lid").qpos[0]), 3))
            objects[spec["id"]] = row
        touching = {}
        for c in self.data.contact[:self.data.ncon]:
            a, b = self._label(c.geom1), self._label(c.geom2)
            if a is None or b is None or a == b:
                continue
            for x, y in ((a, b), (b, a)):
                if x in objects:
                    touching.setdefault(x, set()).add(y)
        self._track.append(dict(t=round(float(self.data.time), 3), o=objects,
                                c={k: sorted(v) for k, v in touching.items()}))

    def present(self, hand):
        q = self.data.qpos[self.qadr[hand]]
        return {j: float(jaw_reading(v) if j == "gripper" else np.degrees(v)) for j, v in zip(ALL, q)}

    def goal(self, hand):
        c = self.data.ctrl[self.act[hand]]
        return {j: float(jaw_reading(v) if j == "gripper" else np.degrees(v)) for j, v in zip(ALL, c)}

    def set_torque_limit(self, hand, joint, value):
        a = self.act[hand][ALL.index(joint)]
        self.torque_limit[hand][joint] = int(value)
        self.model.actuator_forcerange[a] = self._force_range[a] * (int(value) / self.max_torque[joint])

    def set_goal(self, hand, values):
        for j, v in values.items():
            a = self.act[hand][ALL.index(j)]
            low, high = self.model.actuator_ctrlrange[a]
            self.data.ctrl[a] = float(np.clip(jaw_rad(v) if j == "gripper" else np.radians(v), low, high))

    def close(self):
        """Free the renderer's GL context. Twins left open pile up contexts, and after a few the frames
        come back as noise (2026-12-13, many twins in one process)."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def render(self, camera):
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, 480, 640)
        self._renderer.update_scene(self.data, camera=camera)
        return cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)

    def board_mm(self, world_m):
        inv = np.linalg.inv(self.world_from_board)
        return (inv[:3, :3] @ np.asarray(world_m) + inv[:3, 3]) * 1000

    def truth(self):
        """True object poses (grading only): board mm of the centre, height above the table, tilt,
        and which container each object rests in."""
        out = {}
        containers = [o for o in self.scene["objects"] if o.get("shape") == "container"]
        for spec in self.things:
            body = self.data.body(spec["id"])
            centre = body.xpos.copy()
            up = body.xmat.reshape(3, 3)[:, 2]
            row = dict(board_mm=np.round(self.board_mm(centre), 1).tolist(), height_mm=round(float(centre[2] * 1000), 1),
                       tilt_deg=round(float(np.degrees(np.arccos(np.clip(abs(up[2]), -1, 1)))), 1))
            for box in containers:
                if box["id"] == spec["id"]:
                    continue
                cbody = self.data.body(box["id"])
                local = cbody.xmat.reshape(3, 3).T @ (centre - cbody.xpos)
                half = np.asarray(box["size_mm"], float) / 2000
                if abs(local[0]) < half[0] and abs(local[1]) < half[1] and -half[2] < local[2] < half[2] + 0.03:
                    row["inside"] = box["id"]
            out[spec["id"]] = row
        return out


class SimClock:
    """time.monotonic / time.sleep in simulated seconds; everything else is the time module."""

    def __init__(self, twin):
        self.twin = twin

    def monotonic(self):
        return float(self.twin.data.time)

    def sleep(self, seconds):
        if seconds > 0:
            self.twin.step(seconds)

    def __getattr__(self, name):
        return getattr(time, name)


class TwinBus:
    is_calibrated = True

    def __init__(self, twin, hand):
        self.twin, self.hand = twin, hand

    def connect(self, handshake=True):
        pass

    def disconnect(self, disable_torque=True):
        if disable_torque:
            self.twin.torque[self.hand] = False

    def sync_read(self, register, normalize=True, num_retry=0):
        if register == "Present_Position":
            return self.twin.present(self.hand)
        if register == "Goal_Position":
            return self.twin.goal(self.hand)
        if register == "Torque_Enable":
            return {j: int(self.twin.torque[self.hand]) for j in ALL}
        if register == "Present_Load":
            force = self.twin.data.actuator_force[self.twin.act[self.hand]]
            return {j: int(round(f / 2.94 * 1000)) for j, f in zip(ALL, force)}
        if register == "Present_Current":   # magnitude, in STS3215 units: torque over stall torque, times stall current
            force = self.twin.data.actuator_force[self.twin.act[self.hand]]
            return {j: int(round((IDLE_MA + abs(f) / STALL_NM * STALL_MA) / real_arm.CURRENT_MA)) for j, f in zip(ALL, force)}
        if register == "Present_Temperature":
            return {j: 30 for j in ALL}
        if register == "Torque_Limit":
            return dict(self.twin.torque_limit[self.hand])
        if register == "Max_Torque_Limit":
            return dict(self.twin.max_torque)
        raise KeyError(register)

    def sync_write(self, register, values, normalize=True, num_retry=0):
        if register == "Goal_Position":
            self.twin.set_goal(self.hand, values)

    def write(self, data_name, motor, value, normalize=True, num_retry=0):
        if data_name == "Torque_Limit":
            self.twin.set_torque_limit(self.hand, motor, value)


class TwinRobot:
    """LeRobot's SO101Follower surface: send_action caps each goal to max_step of the present position."""

    def __init__(self, twin, hand, max_step):
        self.twin, self.hand, self.max_step = twin, hand, max_step
        self.bus = TwinBus(twin, hand)

    def send_action(self, action):
        goal = {k.removesuffix(".pos"): float(v) for k, v in action.items()}
        if self.max_step is not None:
            present = self.twin.present(self.hand)
            goal = {j: present[j] + float(np.clip(v - present[j], -self.max_step, self.max_step)) for j, v in goal.items()}
        self.twin.set_goal(self.hand, goal)
        return {f"{j}.pos": v for j, v in goal.items()}


class TwinBackend:
    name = "twin"

    def __init__(self, twin, max_step_deg=real_arm.MAX_STEP_DEG):
        self.twin = twin
        self.max_step = max_step_deg
        self.state_dir = twin.state_dir
        self.wave = types.SimpleNamespace(
            FOLDED=FOLDED, FOLDED_WINDOW=FOLDED_WINDOW, DOWN_WINDOW=25.0, RAISED=RAISED, BODY_SPEED=400,
            zero_turn_counts=lambda robot: None, limit_speed=lambda robot, limited: None,
            switch_on=lambda robot: twin.torque.__setitem__(robot.hand, True),
            check_joints=lambda robot, start, joints=None: None)
        self.first = types.SimpleNamespace(joint_limits=self.joint_limits)

    def make_robot(self, hand):
        return TwinRobot(self.twin, hand, self.max_step)

    def joint_limits(self, robot, joint):
        if joint == "gripper":
            return 0.0, 100.0
        low, high = np.degrees(self.twin.model.jnt_range[self.twin.model.joint(f"{robot.hand}_{joint}").id])
        return float(low), float(high)

    def extra(self, robot):
        return dict(actuator_force_Nm={j: round(float(f), 3) for j, f in
                                       zip(ALL, self.twin.data.actuator_force[self.twin.act[robot.hand]])})


class TwinCamera:
    """The perception.tower.Tower surface over a rendered twin camera."""

    def __init__(self, twin, name):
        self.twin, self.name = twin, name

    def read(self):
        return self.twin.render(self.name)

    def close(self):
        pass
