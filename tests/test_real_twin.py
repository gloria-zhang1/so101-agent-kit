"""The real-arm bench on the station twin: today's real failure reproduced and fixed, a full
put-it-in-the-box task, both hands, and skills that report failure instead of claiming success."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from harness import real_bench, real_twin  # noqa: E402
from motion import real_arm  # noqa: E402

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]

DESK = str(real_twin.ROOT / "eval/real_scenes/desk.json")
REACH = str(real_twin.ROOT / "eval/real_scenes/reach_set.json")
# The desk with the tube placed rather than pushed: where a pushed tube stops varies by several mm, and the
# right-hand cases after a push sat on the edge of the reach and clearance rules (2026-12-16). See each file's note.
TUBE_RIGHT = str(Path(__file__).parent / "scenes" / "desk_tube_right.json")
TUBE_BY_LEFT_ARM = str(Path(__file__).parent / "scenes" / "desk_tube_by_left_arm.json")


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(real_bench, "ROOT", tmp_path)
    monkeypatch.setattr(real_arm, "CLOCK", real_arm.CLOCK)   # restored after each test
    state = str(tmp_path / "twin")

    def call(scene, calls, *extra, fresh=False):
        argv = ["--twin", "--scene", scene, "--twin-state", state, *(["--fresh"] if fresh else []), *extra,
                "run", "--calls", json.dumps(calls)]
        return real_bench.main(argv)

    def truth(scene):
        return real_twin.Twin(scene, state_dir=state).truth()

    return call, truth


def _arm(tmp_path, max_step):
    twin = real_twin.Twin(DESK, state_dir=tmp_path / f"cap{max_step}", fresh=True)
    real_arm.CLOCK = real_twin.SimClock(twin)
    arm = real_arm.RealArm("left", backend=real_twin.TwinBackend(twin, max_step))
    arm.__enter__()
    arm.power_on()
    arm.raise_up()
    return arm


@pytest.mark.parametrize("max_step, lifts", [(5.0, False), (30.0, True)])
def test_stretched_shoulder_lifts_only_with_the_new_goal_cap(tmp_path, max_step, lifts):
    """2026-12-12: the left arm stretched about 28 cm forward could not lift (LeRobot's 5-degree goal
    cap, P-only servos). The 30-degree cap and the learned load offset fix it."""
    try:
        arm = _arm(tmp_path, max_step)
        arm.move({"shoulder_pan": 9.5, "shoulder_lift": 48.7, "elbow_flex": -42.0, "wrist_flex": 92.5,
                  "wrist_roll": 111.0}, timeout_s=4)
        if max_step == 5.0:   # the old controller: no load offset
            arm.bias = {j: 0.0 for j in real_arm.ARM}
            real_arm.BIAS_MAX_DEG, saved = 0.0, real_arm.BIAS_MAX_DEG
        try:
            arrived, off = arm.move({"shoulder_lift": 40.0}, timeout_s=3)
        finally:
            if max_step == 5.0:
                real_arm.BIAS_MAX_DEG = saved
        assert arrived is lifts, off
    finally:
        real_arm.CLOCK = __import__("time")


def test_desk_task_push_clear_grasp_and_place_in_box(bench):
    call, truth = bench
    log = call(DESK, [{"skill": "push", "hand": "left", "xyz_mm": [-40, -45, 0], "height_mm": 22, "size_mm": 22,
                       "dy_mm": -50}], fresh=True)
    assert log[-1]["result"]["ok"], log[-1]
    tube = truth(DESK)["tube"]["board_mm"]
    log = call(DESK, [{"skill": "grasp", "hand": "left", "xyz_mm": [tube[0], tube[1], 0], "height_mm": 22,
                       "across_deg": 190, "width_mm": 22},
                      {"skill": "place", "hand": "left", "xyz_mm": [55, -40, 0], "height_mm": 55},
                      {"skill": "fold", "hand": "left"}])
    assert all(entry["result"]["ok"] for entry in log), log
    after = truth(DESK)
    assert after["tube"].get("inside") == "open_box"
    assert np.linalg.norm(np.subtract(after["open_box"]["board_mm"][:2], [55, -40])) < 15


def test_right_hand_puts_a_cube_in_the_box(bench):
    call, truth = bench
    log = call(REACH, [{"skill": "grasp", "hand": "right", "xyz_mm": [180, -40, 0], "height_mm": 30, "width_mm": 30,
                        "across_deg": 0},
                       {"skill": "place", "hand": "right", "xyz_mm": [60, -10, 0], "height_mm": 55},
                       {"skill": "fold", "hand": "right"}], fresh=True)
    assert all(entry["result"]["ok"] for entry in log), log
    assert truth(REACH)["cube_a"].get("inside") == "open_box"


def test_contact_sensing_finds_the_table_and_calibrate_tip_records_it(bench):
    call, truth = bench
    log = call(REACH, [{"skill": "calibrate_tip", "hand": "right", "xyz_mm": [150, -120, 0]}], fresh=True)
    result = log[-1]["result"]
    assert result["ok"], result
    assert 0 < result["measurements"]["tip_below_tool_mm"] < 15   # the twin's jaw tip sits a few mm below


def test_calibrate_tip_saves_nothing_when_it_touches_something_above_the_table(bench, tmp_path):
    """2026-12-15, real right arm: calibrate_tip beside a book stack touched the stack 41 mm up and saved it,
    leaving the fingertip estimate 48 mm wrong. A touch well above the expected table must be refused."""
    call, truth = bench
    log = call(REACH, [{"skill": "calibrate_tip", "hand": "right", "xyz_mm": [150, -120, 0]}], fresh=True)
    good = log[-1]["result"]["measurements"]["tip_below_tool_mm"]
    saved = list(tmp_path.rglob("tip-right.json"))
    assert len(saved) == 1, saved
    before = json.loads(saved[0].read_text())
    log = call(REACH, [{"skill": "calibrate_tip", "hand": "right", "xyz_mm": [180, -40, 0]}])   # on top of the 30 mm cube
    result = log[-1]["result"]
    assert not result["ok"] and result["reason"].startswith("landed_on_top"), result
    assert result["measurements"]["touched_above_table_mm"] > 20
    assert json.loads(saved[0].read_text()) == before                  # nothing saved
    assert before["tip_below_tool_mm"] == pytest.approx(good, abs=0.1)


def test_calibrate_tip_recovers_a_far_off_estimate_on_bare_table(bench):
    """The refusal must not lock the arm out: from tonight's kind of error (the tip believed 48 mm lower than it
    is), a touch on bare table starts higher, travels farther, and is accepted."""
    call, truth = bench
    log = call(REACH, [{"skill": "calibrate_tip", "hand": "right", "xyz_mm": [150, -120, 0]}], fresh=True)
    good = log[-1]["result"]["measurements"]["tip_below_tool_mm"]
    log = call(REACH, [{"skill": "set_tip", "hand": "right", "tip_below_tool_mm": good + 48},
                       {"skill": "calibrate_tip", "hand": "right", "xyz_mm": [150, -120, 0]}])
    result = log[-1]["result"]
    assert result["ok"], result
    assert result["measurements"]["tip_below_tool_mm"] == pytest.approx(good, abs=5)
    assert result["measurements"]["change_mm"] == pytest.approx(-48, abs=5)


def _arm_in(state, scene, hand):
    """The twin arm as the last bench call left it (motors on, goal and load offsets as saved)."""
    twin = real_twin.Twin(scene, state_dir=state)
    real_arm.CLOCK = real_twin.SimClock(twin)
    arm = real_arm.RealArm(hand, backend=real_twin.TwinBackend(twin))
    arm.__enter__()
    arm.power_on()
    return arm


@pytest.mark.parametrize("hand, spot", [("right", [150, -120]), ("left", [-150, -120])])
def test_a_descent_ends_eased_off_and_says_when_it_was_held_back(bench, tmp_path, hand, spot):
    """2026-12-15, real right arm (a pinch beside a snack bag, then a calibrate_tip retest): the descent grew
    the shoulder's load offset to its 20-degree cap, never reported the table, and left the hand pressed at
    its deepest goal until the shoulder servo cut out on overcurrent. Whether it touched or ran out, a descent
    now ends with its goal no deeper than the fingertips and its load offsets back near where they started,
    and a range that ran out at the table says the hand was held back."""
    call, truth = bench
    state = tmp_path / "twin"
    assert call(REACH, [{"skill": "calibrate_tip", "hand": hand, "xyz_mm": spot + [0]}], fresh=True)[-1]["result"]["ok"]
    above = {"skill": "move_to", "hand": hand, "xyz_mm": spot + [13 - 60], "max_tilt_deg": 30}
    touched_at = None
    for case in ("free air", "table", "range ends at the table"):
        call(REACH, [above])
        before = json.loads((state / f"{hand}.json").read_text())["bias"]
        max_mm = {"free air": 30, "table": 120, "range ends at the table": (touched_at or 0) + 4}[case]
        fast = 30 if case == "table" else 0                  # the table case also goes the first 30 mm fast
        result = call(REACH, [{"skill": "descend", "hand": hand, "max_mm": max_mm, "fast_mm": fast}])[-1]["result"]
        probe = result["measurements"]
        assert probe["touch"].startswith("Touched" if result["ok"] else "No touch"), probe["touch"]
        if case == "free air":
            assert not result["ok"] and probe["held_back_mm"] < real_bench.HELD_AT_END_MM, result
        elif case == "table":
            assert result["ok"], result
            assert abs(probe["contact_height_above_table_mm"]) < 8, probe
            assert set(probe["peak_current_ma"]) >= {"shoulder_lift", "elbow_flex"}
            trace = json.loads(Path(probe["trace_file"]).read_text())      # kept out of the result, in the run folder
            assert "trace" not in probe and len(trace) >= 3
            assert all(row["settled_ma"]["shoulder_lift"] >= 0 and "moving_ma" in row for row in trace)
            assert trace[-1]["depth_mm"] == pytest.approx(probe["travelled_mm"], abs=0.2)
            touched_at = probe["travelled_mm"]
        else:   # it touched on its last steps: found, or reported as held back, never pressed into
            assert result["ok"] or probe["held_back_mm"] >= real_bench.HELD_AT_END_MM, result
            if not result["ok"]:
                assert "held back" in result["reason"], result
        after = json.loads((state / f"{hand}.json").read_text())["bias"]
        assert max(abs(after[j] - before[j]) for j in before) < 5, (case, before, after)   # real failure: 24 deg
        arm = _arm_in(state, REACH, hand)
        deeper = float((arm.tip_board_mm(arm.goal) - arm.tip_board_mm(arm.read())) @ arm.frames.down_in_board)
        assert deeper < 1.0, (case, deeper)                     # eased off: not pushing toward a deeper goal
        call(REACH, [{"skill": "lift", "hand": hand, "mm": 60}])


@pytest.mark.parametrize("hand, spot", [("right", [150, -120]), ("left", [-150, -120])])
def test_the_current_backstop_ends_a_descent_and_eases_off(bench, tmp_path, monkeypatch, hand, spot):
    """The owner's 1,500 mA backstop (2026-12-15): feeling for contact, an arm joint drawing more than
    DESCENT_LIMIT_MA ends the descent at once, reported as contact stopped_by "current limit", and the hand eases
    off. Here the limit is set below the twin's free-air draw, so the first step trips it."""
    call, truth = bench
    state = tmp_path / "twin"
    assert call(REACH, [{"skill": "calibrate_tip", "hand": hand, "xyz_mm": spot + [0]}], fresh=True)[-1]["result"]["ok"]
    call(REACH, [{"skill": "move_to", "hand": hand, "xyz_mm": spot + [13 - 60], "max_tilt_deg": 30}])
    monkeypatch.setattr(real_arm, "DESCENT_LIMIT_MA", 50.0)
    result = call(REACH, [{"skill": "descend", "hand": hand, "max_mm": 120}])[-1]["result"]
    probe = result["measurements"]
    assert result["ok"] and probe["stopped_by"] == "current limit", result
    assert probe["travelled_mm"] < 10                              # stopped at once, far above the table
    trace = json.loads(Path(probe["trace_file"]).read_text())
    assert trace[-1]["over_limit"] and max(trace[-1]["over_limit"].values()) > 50
    arm = _arm_in(state, REACH, hand)                             # its goal is no deeper than where it stopped
    assert float((arm.tip_board_mm(arm.goal) - np.asarray(probe["contact_board_mm"])) @ arm.frames.down_in_board) < 0.5


@pytest.mark.parametrize("hand, spot", [("right", [150, -120]), ("left", [-150, -120])])
def test_feeling_for_contact_caps_shoulder_and_elbow_torque_then_restores_it(bench, tmp_path, hand, spot):
    """The owner's cap (2026-12-15): while feeling for contact the shoulder lift and elbow servos are held to
    DESCENT_TORQUE_LIMIT (per mille) of their maximum torque, so the press at the table stays below that share of
    the stall current, and the limits are put back afterwards (and on every connect)."""
    call, truth = bench
    state = tmp_path / "twin"
    assert call(REACH, [{"skill": "calibrate_tip", "hand": hand, "xyz_mm": spot + [0]}], fresh=True)[-1]["result"]["ok"]
    call(REACH, [{"skill": "move_to", "hand": hand, "xyz_mm": spot + [13 - 60], "max_tilt_deg": 30}])
    result = call(REACH, [{"skill": "descend", "hand": hand, "max_mm": 120, "fast_mm": 30}])[-1]["result"]
    probe = result["measurements"]
    assert result["ok"] and abs(probe["contact_height_above_table_mm"]) < 8, probe
    cap = real_arm.DESCENT_TORQUE_LIMIT
    assert probe["torque_limit"] == {"shoulder_lift": cap, "elbow_flex": cap}
    half = real_twin.IDLE_MA + cap / 1000 * real_twin.STALL_MA + 20    # the capped share of stall current, with slack
    trace = json.loads(Path(probe["trace_file"]).read_text())
    assert all(max(row["moving_ma"][j], row["settled_ma"][j]) <= half for row in trace for j in real_arm.CAPPED_JOINTS)
    arm = _arm_in(state, REACH, hand)
    assert arm.torque_limits()["shoulder_lift"] == 1000                 # not left capped
    with arm.torque_capped(real_arm.CAPPED_JOINTS, 500) as capped:
        assert capped == {"shoulder_lift": 500, "elbow_flex": 500} and arm.torque_limits()["elbow_flex"] == 500
    assert arm.torque_limits() == {**{j: 1000 for j in real_arm.ARM}, "gripper": 500}


def test_skills_report_failure_rather_than_claim_success(bench):
    """Every ok from grasp or two_hand_grasp must be true in the twin; failures must carry a reason code."""
    call, truth = bench
    log = call(REACH, [{"skill": "grasp", "hand": "left", "xyz_mm": [-60, -40, 0], "height_mm": 22, "width_mm": 22,
                        "across_deg": 190}], fresh=True)
    result = log[-1]["result"]
    tube = truth(REACH)["tube"]
    assert result["ok"] == (tube["height_mm"] > 40), (result["reason"], tube)
    if not result["ok"]:
        assert result["reason"].split(":")[0] in {"missed", "slipped", "landed_on_top", "blocked", "no_contact"}
    log = call(REACH, [{"skill": "fold", "hand": "left"},
                       {"skill": "two_hand_grasp", "xyz_mm": [45, -150, 0], "height_mm": 22, "span_mm": 150}])
    result = log[-1]["result"]
    board = truth(REACH)["flat_board"]
    assert result["ok"] == (board["height_mm"] > 25), (result["reason"], board)


def test_jaw_direction_helpers():
    assert real_arm.table_angle(np.array([1.0, 0, 0])) == pytest.approx(0)
    assert real_arm.table_angle(np.array([0, -1.0, 0])) == pytest.approx(90)    # away from the arms
    assert real_arm.table_angle(np.array([-1.0, 0, 0])) == pytest.approx(180)
    for gap in (10, 30, 60, 90):
        assert real_arm.gap_for_gripper(real_arm.gripper_for_gap(gap)) == pytest.approx(gap, abs=0.5)


def test_roll_for_turns_the_jaw_where_asked(tmp_path):
    try:
        arm = _arm(tmp_path, 30.0)
        point = np.array([150.0, -60.0, -40.0])
        for want in (0, 45, 100, 190, 300):
            roll = arm.roll_for(point, want)
            q, _, _ = arm.solve(point, roll_deg=roll)
            got = arm.jaw_across_deg({**arm.goal, **q})
            assert abs(((got - want + 180) % 360) - 180) < 4, (want, got)
    finally:
        real_arm.CLOCK = __import__("time")


def test_grasp_near_the_base_lifts_lower_instead_of_failing(bench, tmp_path):
    """2026-12-12 trials: grasps close to a base held the thing, then failed as unreachable because an
    80 mm lift with the fingers down was out of reach there. The grasp now lifts lower and succeeds."""
    from eval.real_tasks import twin_scene
    scene_path = tmp_path / "step5-seed1.json"
    scene_path.write_text(json.dumps(twin_scene(5, 1)[0]))
    call, truth = bench
    grasp = dict(skill="grasp", hand="right", xyz_mm=[127, 84, 13], height_mm=33, width_mm=36, across_deg=63,
                 lift_mm=82)
    log = call(str(scene_path), [grasp], fresh=True)
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    assert result["measurements"]["lifted"]["lift_mm"] < 82


# -- measured holding (2026-12-13): a dropped lipstick went unreported, plush ears read as empty ----------

PUSH_TUBE_CLEAR = {"skill": "push", "hand": "left", "xyz_mm": [-40, -45, 0], "height_mm": 22, "size_mm": 22,
                   "dy_mm": -50}


@pytest.mark.parametrize("scene, first, hand, thing, grasp", [
    (DESK, [PUSH_TUBE_CLEAR], "left", "tube", dict(height_mm=22, width_mm=22, across_deg=190)),
    (TUBE_RIGHT, [], "right", "tube", dict(height_mm=22, width_mm=22, across_deg=10)),
    (REACH, [], "right", "cube_a", dict(height_mm=30, width_mm=30, across_deg=0)),
])
def test_grasp_measures_the_hold_with_both_hands_and_two_things(bench, scene, first, hand, thing, grasp):
    call, truth = bench
    if first:
        assert all(e["result"]["ok"] for e in call(scene, first, fresh=True))
    at = truth(scene)[thing]["board_mm"]
    log = call(scene, [dict(skill="grasp", hand=hand, xyz_mm=[at[0], at[1], 0], **grasp), dict(skill="sense", hand=hand)],
               fresh=not first)
    result, sensed = log[0]["result"], log[1]["result"]["measurements"]
    grip = result["measurements"]["grip"]
    assert result["ok"], result["reason"]
    assert truth(scene)[thing]["height_mm"] > 40                       # really held up
    assert grip["verdict"] == "holding" and grip["above_empty"] >= real_arm.HELD_MARGIN
    assert grip["empty_close"].startswith("measured")                  # measured at the session's first switch-on
    assert grip["current_ma"] > 3 * grip["empty_current_ma"]           # the jaw servo works to squeeze it
    assert sensed["holding"] is True and sensed["grip"]["verdict"] == "holding"
    assert Path(result["measurements"]["wrist_check"]).exists()        # the before/after picture between the jaw tips


def test_the_body_keep_out_names_the_wrist_camera_and_the_other_side_clears(bench):
    """The owner, 2026-12-14: the camera on the back of the hand is what strikes the other arm. Reaching toward the
    folded left arm with the jaw opening at 190 deg turns the right wrist camera into the left hand; the same
    jaw line at 10 deg puts the camera on the far side. The tube lies beside the folded left arm, at a spot where
    both answers held with the tube moved 6 mm and turned 10 deg each way."""
    call, truth = bench
    at = truth(TUBE_BY_LEFT_ARM)["tube"]["board_mm"]
    grasp = dict(skill="grasp", hand="right", xyz_mm=[at[0], at[1], 0], height_mm=22, width_mm=22)
    result = call(TUBE_BY_LEFT_ARM, [dict(grasp, across_deg=190)], fresh=True)[0]["result"]
    assert not result["ok"] and "right wrist camera" in result["reason"] and "of the left" in result["reason"]
    assert "across_deg + 180" in result["reason"]
    result = call(TUBE_BY_LEFT_ARM, [dict(grasp, across_deg=10)])[0]["result"]
    assert result["ok"], result["reason"]
    assert truth(TUBE_BY_LEFT_ARM)["tube"]["height_mm"] > 40


def test_a_grasp_on_bare_table_reads_empty(bench):
    call, truth = bench
    log = call(REACH, [dict(skill="grasp", hand="right", xyz_mm=[150, -120, 0], height_mm=30, width_mm=30,
                            across_deg=0), dict(skill="sense", hand="right")], fresh=True)
    result = log[0]["result"]
    assert not result["ok"] and result["reason"].startswith("missed"), result["reason"]
    assert result["measurements"]["grip"]["verdict"] == "empty"
    assert "soft: true" in result["reason"] and Path(result["measurements"]["wrist_check"]).exists()
    assert result["status"] == "failed" and result["failed_stage"] == "close"          # it moved, then missed


def test_a_soft_grasp_that_closes_to_empty_is_unconfirmed_not_missed(bench):
    """A plush ear squashes flat: the jaw reads as on nothing. With soft: true the run-time model gets
    hold_unconfirmed and the wrist picture, and the hand counts as holding until it looks."""
    call, truth = bench
    log = call(REACH, [dict(skill="grasp", hand="right", xyz_mm=[150, -120, 0], height_mm=30, width_mm=30,
                            across_deg=0, soft=True)], fresh=True)
    result = log[0]["result"]
    assert not result["ok"] and result["reason"].startswith("hold_unconfirmed"), result["reason"]
    assert result["measurements"]["grip"]["held_by"] == "soft"
    log = call(REACH, [dict(skill="sense", hand="right")])
    assert log[0]["result"]["measurements"]["holding"] is True


@pytest.mark.parametrize("hand, at", [("right", [170, -60]), ("left", [-30, -60])])
def test_a_thin_rigid_plate_counts_as_held_by_the_jaw_current(bench, tmp_path, hand, at):
    """9 mm across the jaw stops it just above its empty close, where position alone cannot tell; the
    jaw servo's current, well above its empty-close current, can."""
    scene = tmp_path / "plate.json"
    scene.write_text(json.dumps(dict(note="a thin upright plate", objects=[dict(
        id="plate", shape="box", size_mm=[60, 9, 40], board_mm=at, yaw_deg=0, mass_g=20, rgba=".2 .6 .2 1")])))
    call, truth = bench
    log = call(str(scene), [dict(skill="grasp", hand=hand, xyz_mm=[*at, 0], height_mm=40, width_mm=9,
                                 across_deg=90)], fresh=True)
    result = log[0]["result"]
    grip = result["measurements"]["grip"]
    assert result["ok"], result["reason"]
    assert grip["above_empty"] < real_arm.HELD_MARGIN and grip["verdict"] == "holding"
    assert truth(str(scene))["plate"]["height_mm"] > 60


def test_a_drop_during_a_carry_fails_the_carrying_call(bench, tmp_path):
    """The 2026-12-12 lipstick fell out during a move_to that reported success. Every call is now
    followed by a measured holding check."""
    import mujoco as mj
    call, truth = bench
    log = call(REACH, [dict(skill="grasp", hand="right", xyz_mm=[180, -40, 0], height_mm=30, width_mm=30,
                            across_deg=0)], fresh=True)
    assert log[0]["result"]["ok"], log[0]["result"]["reason"]
    twin = real_twin.Twin(REACH, state_dir=tmp_path / "twin")         # the thing leaves the jaw between batches
    adr = twin.model.jnt_qposadr[twin.model.body("cube_a").jntadr[0]]
    twin.data.qpos[adr:adr + 3] = [0.6, 0.6, 0.05]
    twin.data.qvel[:] = 0
    mj.mj_forward(twin.model, twin.data)
    twin.save()
    log = call(REACH, [dict(skill="move_to", hand="right", xyz_mm=[60, -10, 0], height_mm=55, above_mm=60),
                       dict(skill="place", hand="right", xyz_mm=[60, -10, 0], height_mm=55)])
    assert len(log) == 1, "the batch stops at the drop"
    result = log[0]["result"]
    assert not result["ok"] and result["reason"].startswith("slipped: The right hand let go during move_to")


class _Bus:
    def __init__(self, gripper, current=None):
        self.gripper, self.current = gripper, current

    def sync_read(self, register, normalize=True, num_retry=0):
        if register == "Present_Position":
            return {j: (self.gripper if j == "gripper" else 0.0) for j in real_arm.ALL}
        if register == "Present_Current" and self.current is not None:
            return {j: (round(self.current / real_arm.CURRENT_MA) if j == "gripper" else 3) for j in real_arm.ALL}
        raise KeyError(register)                                       # no current reading: position only


def _jaw(gripper, *, empty=3.0, empty_ma=None, current=None, goal=0.0, holding=False, held_at=None, held_by="jaw",
         state_dir=None):
    import types
    arm = real_arm.RealArm.__new__(real_arm.RealArm)
    arm.hand = "left"
    arm.robot = types.SimpleNamespace(bus=_Bus(gripper, current), send_action=lambda action: action)
    arm.backend = types.SimpleNamespace(state_dir=state_dir, name="test")
    arm.empty_grip = None if empty is None else dict(reading=empty, current_ma=empty_ma, at="test")
    arm.goal = {j: 0.0 for j in real_arm.ALL} | {"gripper": goal}
    arm.bias = {j: 0.0 for j in real_arm.ARM}
    arm.holding, arm.held_at, arm.held_by = holding, held_at, held_by
    return arm


@pytest.mark.parametrize("gripper, goal, verdict", [
    (3.4, 0.0, "empty"),          # the bear's ears on 2026-12-12 read 2.4-3.5 with empty closes of 2.4-3.0
    (4.5, 0.0, "unconfirmed"),    # just above the empty close: squashed flat, or nothing
    (6.0, 0.0, "holding"),
    (30.0, 22.0, "holding"),      # stalled 8 short of its goal: squeezing something
    (22.3, 22.0, "open"),         # at its goal: nothing holds it open (a rigid thing fell out)
])
def test_grip_verdicts_against_the_empty_close(gripper, goal, verdict):
    arm = _jaw(gripper, goal=goal)
    grip = arm.grip()
    assert grip["verdict"] == verdict, grip
    assert grip["current_ma"] is None                                  # a bus without current still gives a verdict


def test_jaw_current_well_above_its_empty_close_current_means_squeezing():
    assert _jaw(4.5, empty_ma=60.0, current=470.0).grip()["verdict"] == "holding"       # thin and rigid
    assert _jaw(4.5, empty_ma=60.0, current=75.0).grip()["verdict"] == "unconfirmed"    # soft, or nothing
    assert _jaw(3.4, empty_ma=60.0, current=470.0).grip()["verdict"] == "empty"         # at the empty close


def test_a_lower_close_on_nothing_is_empty_and_keeps_the_reference(tmp_path, monkeypatch):
    """Real arms, 2026-12-13: after losing a squeezed thing the jaw drove on to 0.7, below its 2.36
    empty close from open. That reads as empty, and the reference (the grasp case) stays."""
    monkeypatch.setattr(real_arm, "move_together", lambda pairs, step=None: None)
    monkeypatch.setattr(real_arm, "CLOCK", type("Clock", (), {"sleep": staticmethod(lambda s: None),
                                                              "monotonic": staticmethod(lambda: 0.0)})())
    arm = _jaw(0.7, empty=2.36, state_dir=tmp_path)
    assert arm.close() == (False, 0.7)
    assert arm.grip()["verdict"] == "empty" and arm.empty_reading() == 2.36
    assert _jaw(0.7, empty=2.36, state_dir=tmp_path).close(soft=True) == (True, 0.7)       # soft: kept as a hold


def test_without_a_measured_empty_close_the_old_rule_holds():
    assert _jaw(5.9, empty=None)._verdict(5.9, 0.0) == "unconfirmed"
    assert _jaw(6.1, empty=None)._verdict(6.1, 0.0) == "holding"
    assert "not measured" in _jaw(6.1, empty=None).grip()["empty_close"]


def test_still_holding_is_measured_and_two_hand_holds_are_not_jaw_holds():
    assert _jaw(30.0, goal=22.0, holding=True, held_at=30.0).still_holding()
    assert not _jaw(22.3, goal=22.0, holding=True, held_at=30.0).still_holding()     # fell out
    assert not _jaw(24.0, goal=16.0, holding=True, held_at=30.0).still_holding()     # closed 6 past its first grip
    assert not _jaw(30.0, goal=22.0, holding=False).still_holding()                  # never gripped
    assert _jaw(3.0, holding=True, held_by="two_hand").still_holding()               # jaw shut, held between hands
    assert _jaw(3.0, holding=True, held_by="soft").still_holding()                   # squashed flat: ask the camera


def test_empty_close_refuses_a_jaw_that_is_holding_or_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(real_arm, "move_together", lambda pairs, step=None: None)
    monkeypatch.setattr(real_arm, "CLOCK", type("Clock", (), {"sleep": staticmethod(lambda s: None),
                                                              "monotonic": staticmethod(lambda: 0.0)})())
    with pytest.raises(ValueError, match="holding something"):
        _jaw(3.0, holding=True).measure_empty_grip()
    with pytest.raises(ValueError, match="between the jaws"):
        _jaw(20.0).measure_empty_grip()


# -- pinch (2026-12-13): soft and bunched things, taken from above ------------------------------------

def _cube_scene(tmp_path, at):
    scene = tmp_path / "cube.json"
    scene.write_text(json.dumps(dict(note="a cube in reach", objects=[dict(
        id="cube", shape="box", size_mm=[30, 30, 30], board_mm=at, yaw_deg=15, mass_g=40, rgba=".8 .2 .2 1")])))
    return str(scene)


@pytest.mark.parametrize("hand, thing", [("left", "tube"), ("right", "tube"), ("left", "cube"), ("right", "cube")])
def test_pinch_takes_things_from_above_with_both_hands(bench, tmp_path, hand, thing):
    """Real session 1: on a bunched cloth, grasp's fixed jaw found no free table beside it, and a pinch
    from above (descend to contact, press in, close, lift) took it. The generality gate: both hands,
    a lying tube and a cube."""
    call, truth = bench
    if thing == "tube" and hand == "left":
        scene = DESK
        assert all(e["result"]["ok"] for e in call(scene, [PUSH_TUBE_CLEAR], fresh=True))
        at, h = truth(scene)["tube"]["board_mm"][:2], 22
    elif thing == "tube":
        scene, h = TUBE_RIGHT, 22
        at = truth(scene)["tube"]["board_mm"][:2]
    else:
        at = [-40, -60] if hand == "left" else [140, -80]
        scene, h = _cube_scene(tmp_path, at), 30
    log = call(scene, [dict(skill="pinch", hand=hand, xyz_mm=[*at, 0], height_mm=h, width_mm=h, across_deg=190
                            if thing == "tube" else 0)], fresh=not (thing == "tube" and hand == "left"))
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    assert result["measurements"]["grip"]["verdict"] == "holding"
    assert truth(scene)[thing]["height_mm"] > 60


def test_pinch_on_nothing_is_an_unconfirmed_soft_hold_not_a_false_ok(bench):
    call, truth = bench
    log = call(REACH, [dict(skill="pinch", hand="right", xyz_mm=[150, -120, 0], height_mm=0)], fresh=True)
    result = log[0]["result"]
    assert not result["ok"] and result["reason"].startswith("hold_unconfirmed"), result["reason"]
    assert result["measurements"]["grip"]["held_by"] == "soft"


# -- table survey (step 3): where the real table is, against the calibrated one ------------------------

def test_table_plane_fit_recovers_an_offset_and_tilted_table():
    import math
    from motion import table_plane
    xy = [[-150, -110], [-60, -110], [-140, 20], [-80, 60], [-20, 60], [-130, -60]]
    tilt = math.radians(2.0)
    heights = [-30.0 + math.tan(tilt) * x for x, y in xy]               # 30 mm low, rising 2 degrees along +x
    fit = table_plane.fit(xy, heights)
    assert fit["tilt_deg"] == pytest.approx(2.0, abs=0.01) and fit["rms_mm"] < 0.1
    assert fit["lower_toward_board_xy"] == pytest.approx([-1.0, 0.0], abs=1e-3)
    with pytest.raises(ValueError):
        table_plane.fit(xy[:2], heights[:2])


@pytest.mark.parametrize("hand, spots", [
    ("right", [[150, -120], [220, -100], [250, -20], [240, 50], [170, 70], [120, 80]]),
    ("left", [[-130, -60], [-140, 20], [-80, 60], [-20, 60], [-150, -110], [-60, -110]]),
])
def test_table_survey_finds_the_twin_table_flat_with_both_hands(bench, hand, spots):
    call, truth = bench
    log = call(REACH, [dict(skill="table_survey", hand=hand, points=[dict(xyz_mm=[x, y, 0]) for x, y in spots])],
               fresh=True)
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    plane = result["measurements"]["plane"]
    assert plane["spots"] == 6 and plane["tilt_deg"] < 1.0 and plane["rms_mm"] < 1.0
    assert abs(plane["offset_mm"]) < 15                                 # the twin's fingertip, uncalibrated


def test_a_saved_table_correction_moves_fingertip_targets_and_readings(tmp_path):
    """Session 2: the right arm believed its fingertip was up to 10 mm above the real table at far reach.
    With the survey's plane saved, a target height is a real-table height."""
    try:
        arm = _arm(tmp_path, 30.0)
        target = np.array([-40.0, -60.0, -60.0])
        arm.reach(target)
        plain = arm.tip_board_mm()
        arm.save_table_fix(dict(coef=[10.0, 0.0, 0.0], offset_mm=10.0, tilt_deg=0.0, rms_mm=0.0), [], "test")
        assert np.allclose(arm.tip_board_mm(), plain + 10.0 * arm.frames.down_in_board, atol=1e-6)
        facts = arm.reach(target)                      # the arm now sends its believed tip 10 mm higher
        assert facts["tip_error_mm"] < 3
        believed = arm.tool_board_mm() + arm.tip_below_tool_mm * arm.frames.down_in_board
        assert abs(float((target - believed) @ arm.frames.down_in_board) - 10.0) < 3
        arm.save_tip(arm.tip_below_tool_mm + 2.0, "test")   # a new fingertip estimate drops the old plane
        assert arm.table_fix is None and not arm._table_file().exists()
    finally:
        real_arm.CLOCK = __import__("time")


def test_table_survey_saves_its_plane_and_measures_without_it(bench, tmp_path):
    call, truth = bench
    spots = [dict(xyz_mm=[x, y, 0]) for x, y in [[150, -120], [220, -100], [250, -20], [240, 50]]]
    first = call(REACH, [dict(skill="table_survey", hand="right", points=spots, save=True)], fresh=True)[0]["result"]
    assert first["ok"] and first["measurements"]["saved"]
    saved = json.loads((tmp_path / "twin" / "table-right.json").read_text())
    assert saved["coef"] == first["measurements"]["plane"]["coef"]
    again = call(REACH, [dict(skill="table_survey", hand="right", points=spots)])[0]["result"]
    assert abs(again["measurements"]["plane"]["offset_mm"] - first["measurements"]["plane"]["offset_mm"]) < 1.5
    sensed = call(REACH, [dict(skill="sense", hand="right")])[0]["result"]["measurements"]
    assert sensed["table_fix"]["offset_mm"] == first["measurements"]["plane"]["offset_mm"]


def test_a_saved_correction_keeps_the_tilt_only_when_it_explains_the_scatter(tmp_path):
    """Session 2: the real arms' fitted tilts explained 16% and 40% of the spot-to-spot scatter, so
    only the mean offset is kept; a clean tilt is kept whole."""
    import math
    from motion import table_plane
    xy = [[-150, -110], [-60, -110], [-140, 20], [-80, 60], [-20, 60], [-130, -60]]
    clean = table_plane.fit(xy, [-30.0 + math.tan(math.radians(2)) * x for x, y in xy])
    real_left = table_plane.fit([[69.1, 17.0], [-33.7, 22.7], [-57.6, -67.1], [-133.8, -27.5], [-208.7, -56.3],
                                 [-277.5, -13.9]], [5.1, 12.6, 6.5, 10.7, 10.5, -2.1])
    assert clean["tilt_explains"] > 0.99 and real_left["tilt_explains"] < 0.6
    try:
        arm = _arm(tmp_path, 30.0)
        assert arm.save_table_fix(clean, [], "test")["uses_tilt"]
        fix = arm.save_table_fix(real_left, [], "test")
        assert not fix["uses_tilt"] and fix["coef"] == [real_left["offset_mm"], 0.0, 0.0]
    finally:
        real_arm.CLOCK = __import__("time")


def test_the_jaws_squeeze_only_at_the_tips():
    """The owner, 2026-12-13: only the front of the jaws grips. The closed gap grows behind the tips, so a
    thin or soft thing pushed deep is not held; pinch presses in only 3 mm by default."""
    assert real_arm.closed_gap_at_depth(0) < 7 < real_arm.closed_gap_at_depth(8) < real_arm.closed_gap_at_depth(40)
    assert "tips" in real_arm.JAW_SHAPE_NOTE
    assert "press_mm (default 3)" in real_bench.Bench.pinch.__doc__


# -- locate (step 5): where a thing is from the tower picture ---------------------------------------------

def _box_px(twin, name):
    """The pixel box around a thing, as the run-time model would draw it, from its true pose."""
    spec = next(o for o in twin.scene["objects"] if o["id"] == name)
    size = np.asarray(spec["size_mm"], float)
    if spec.get("shape") == "cylinder":
        size = np.array([size[1], size[0], size[0]]) if spec.get("lying") else np.array([size[0], size[0], size[1]])
    body = twin.data.body(name)
    inv = np.linalg.inv(twin.world_from_board)
    pts = []
    for corner in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
        world = body.xpos + body.xmat.reshape(3, 3) @ (corner * size / 2000)
        pts.append((inv[:3, :3] @ world + inv[:3, 3]) * 1000)
    px = np.array([p for p in real_bench.tower.project(pts) if p is not None], float)
    return [*(px.min(axis=0) - 6), *(px.max(axis=0) + 6)]


@pytest.mark.parametrize("name, height", [("cube_a", 30), ("tube", 22), ("flat_board", 22), ("open_box", 55)])
def test_locate_from_a_box_finds_the_centre_within_10_mm(tmp_path, monkeypatch, name, height):
    """The report's exit check for step 5: 10 mm or better. Prompted by a box around the thing and its
    height, as the run-time model gives them."""
    monkeypatch.setattr(real_bench, "ROOT", tmp_path)
    state = tmp_path / "twin"
    twin = real_twin.Twin(REACH, state_dir=state, fresh=True)
    box = _box_px(twin, name)
    found = real_bench.main(["--twin", "--scene", REACH, "--twin-state", str(state), "locate", "--box",
                             *map(str, box), "--height-mm", str(height)])
    true = real_bench.tower.on_table(np.array(twin.truth()[name]["board_mm"], float))
    assert np.linalg.norm(np.array(found["centre_board_mm"][:2]) - true[:2]) < 10
    assert found["top_height_mm"] == height and set(found["reach"]) == {"left", "right"}


def _sam_ready():
    from perception import locate
    return locate.sam() is not None


@pytest.mark.skipif(not _sam_ready(), reason="SAM 2.1 or its checkpoint is not installed here")
def test_locate_uses_sam_when_installed_and_grabcut_otherwise(tmp_path, monkeypatch):
    from perception import locate
    twin = real_twin.Twin(REACH, state_dir=tmp_path / "twin", fresh=True)
    image = twin.render("tower")
    box = _box_px(twin, "flat_board")
    true = real_bench.tower.on_table(np.array(twin.truth()["flat_board"]["board_mm"], float))
    with_sam = locate.at_pixel(image, box=box, height_mm=22)
    assert with_sam["method"].startswith("SAM 2.1")
    assert np.linalg.norm(np.array(with_sam["centre_board_mm"][:2]) - true[:2]) < 5
    assert abs(with_sam["footprint_mm"][0] - 150) < 10 and abs(with_sam["footprint_mm"][1] - 110) < 10
    monkeypatch.setenv("LOCATE_SEGMENTER", "grabcut")
    assert locate.at_pixel(image, box=box, height_mm=22)["method"].startswith("GrabCut")


# -- carry (step 6): pick up and put down, checking each stage ---------------------------------------------

def test_carry_puts_a_cube_in_the_box_with_the_right_hand(bench):
    call, truth = bench
    log = call(REACH, [dict(skill="carry", hand="right", xyz_mm=[180, -40, 0], height_mm=30, width_mm=30, across_deg=0,
                            to_xyz_mm=[60, -10, 0], to_height_mm=55)], fresh=True)
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    assert truth(REACH)["cube_a"].get("inside") == "open_box"


def test_carry_puts_the_tube_in_the_box_with_the_left_hand(bench):
    call, truth = bench
    assert call(DESK, [PUSH_TUBE_CLEAR], fresh=True)[0]["result"]["ok"]
    at = truth(DESK)["tube"]["board_mm"]
    log = call(DESK, [dict(skill="carry", hand="left", xyz_mm=[at[0], at[1], 0], height_mm=22, width_mm=22,
                           across_deg=190, to_xyz_mm=[55, -40, 0], to_height_mm=55)])
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    assert truth(DESK)["tube"].get("inside") == "open_box"


def test_carry_moves_a_cube_to_a_table_spot_with_the_left_hand(bench, tmp_path):
    call, truth = bench
    scene = _cube_scene(tmp_path, [-40, -60])
    log = call(scene, [dict(skill="carry", hand="left", xyz_mm=[-40, -60, 0], height_mm=30, width_mm=30, across_deg=0,
                            to_xyz_mm=[20, -110, 0], to_height_mm=0)], fresh=True)
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    end = truth(scene)["cube"]["board_mm"]
    assert np.linalg.norm(np.subtract(end[:2], [20, -110])) < 25


def test_carry_refuses_an_unreachable_place_before_anything_moves(bench):
    call, truth = bench
    before = truth(REACH)
    log = call(REACH, [dict(skill="carry", hand="left", xyz_mm=[-60, -40, 0], height_mm=22, width_mm=22, across_deg=190,
                            to_xyz_mm=[330, -200, 0], to_height_mm=0)], fresh=True)
    result = log[0]["result"]
    assert result["reason"].startswith("unreachable") and result["failed_stage"] == "reach"
    assert result["status"] == "refused"


def test_carry_confirms_the_placement_with_locate(bench):
    """check_box: pixels around where the thing should end up, as the model draws it from the picture."""
    call, truth = bench
    tower = real_bench.tower
    target = np.array([60.0, -10.0, 0.0])
    region = [tower.above_table(tower.on_table(target + [dx, dy, 0]), h) for dx in (-25, 25) for dy in (-25, 25)
              for h in (0, 35)]
    px = np.array(tower.project(region), float)
    check_box = [*(px.min(axis=0) - 6), *(px.max(axis=0) + 6)]
    log = call(REACH, [dict(skill="carry", hand="right", xyz_mm=[180, -40, 0], height_mm=30, width_mm=30, across_deg=0,
                            to_xyz_mm=target.tolist(), to_height_mm=55, check_box=check_box, check_height_mm=33)],
               fresh=True)
    result = log[0]["result"]
    assert result["ok"], result["reason"]
    assert result["measurements"]["placement"]["off_mm"] < 30
    assert truth(REACH)["cube_a"].get("inside") == "open_box"


def test_the_keep_out_refuses_a_reach_beside_the_folded_other_arm(bench):
    """2026-12-13: a right-hand table touch at about (-52, 62) brought its wrist camera almost into the
    folded left arm. Such a move is now refused before anything moves."""
    call, truth = bench
    log = call(REACH, [dict(skill="table_survey", hand="right", points=[dict(xyz_mm=[-52, 62, 0]),
                                                                       dict(xyz_mm=[150, -120, 0]),
                                                                       dict(xyz_mm=[220, -100, 0]),
                                                                       dict(xyz_mm=[240, 50, 0])])], fresh=True)
    result = log[0]["result"]
    assert result["ok"], result["reason"]                          # the survey goes on without that spot
    skipped = result["measurements"]["spots"][0]
    assert "right wrist camera" in skipped["error"] and "of the left" in skipped["error"], skipped   # the body model
    assert result["measurements"]["plane"]["spots"] == 3


# -- align (step 6): centre the open jaws over a thing by the wrist camera -----------------------------------

def _red_px(path):
    """Stands in for the model pointing at the thing in a wrist picture."""
    import cv2
    hsv = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2HSV).astype(int)
    mask = ((hsv[:, :, 0] < 8) | (hsv[:, :, 0] > 172)) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 80)
    ys, xs = np.nonzero(mask)
    return [float(xs.mean()), float(ys.mean())] if len(xs) > 30 else None


def _thing_scene(tmp_path, name, thing, at):
    shape = (dict(shape="box", size_mm=[30, 30, 30], yaw_deg=15) if thing == "cube" else
             dict(shape="cylinder", size_mm=[22, 80], yaw_deg=70))
    scene = tmp_path / f"{name}.json"
    scene.write_text(json.dumps(dict(note=f"a {thing}", objects=[dict(id=thing, board_mm=at, mass_g=40,
                                                                      rgba=".8 .2 .2 1", **shape)])))
    return str(scene)


def _jaw_middle(state, scene, hand):
    twin = real_twin.Twin(scene, state_dir=state)
    real_arm.CLOCK = real_twin.SimClock(twin)
    arm = real_arm.RealArm(hand, backend=real_twin.TwinBackend(twin))
    q = arm.read()
    middle = arm.tip_board_mm(q) + arm.jaw_axis_board(q) * real_arm.gap_for_gripper(q["gripper"]) / 2
    twin.close()
    return middle


ALIGN_CASES = {"right": dict(teach=[150, -70], cube=([110, -60], (15, -15)), tube=([130, -90], (-18, -14))),
               "left": dict(teach=[-20, -80], cube=([-60, -40], (12, -16)), tube=([-40, -60], (-15, 18)))}


@pytest.mark.skipif(not _sam_ready(), reason="align tracks with SAM 2.1; its checkpoint is not installed here")
@pytest.mark.parametrize("hand, thing", [("right", "cube"), ("right", "tube"), ("left", "cube"), ("left", "tube")])
def test_align_centres_the_open_jaws_over_a_thing_from_a_rough_position(bench, tmp_path, hand, thing):
    """Taught once per hand on a cube (centre the open jaws over it, rise 70 mm, point at it), align then
    brings the jaws over another thing from a position about 2.5 cm off, by the wrist camera alone: come
    over, point, follow it with test moves and corrections, step over allowing for the lean."""
    call, truth = bench
    state = str(tmp_path / "twin")
    case = ALIGN_CASES[hand]
    teach_scene = _thing_scene(tmp_path, "teach", "cube", case["teach"])
    shown = call(teach_scene, [dict(skill="teach_align", hand=hand, xyz_mm=[*case["teach"], 0], height_mm=30,
                                    width_mm=30, across_deg=0)], fresh=True)[0]["result"]
    assert shown["ok"], shown["reason"]
    marked = call(teach_scene, [dict(skill="teach_align", hand=hand,
                                     wrist_px=_red_px(shown["measurements"]["photos"][f"{hand}_wrist"]))])[0]["result"]
    assert marked["ok"], marked["reason"]
    taught = (Path(state) / f"align-{hand}.json").read_text()

    at, off = case[thing]
    height = 30 if thing == "cube" else 22
    scene = _thing_scene(tmp_path, "align", thing, at)
    call(scene, [], fresh=True)
    (Path(state) / f"align-{hand}.json").write_text(taught)
    guess = [at[0] + off[0], at[1] - off[1], 0]
    asked = call(scene, [dict(skill="align", hand=hand, xyz_mm=guess, height_mm=height)])[0]["result"]
    assert asked["reason"].startswith("precondition_failed") and asked["failed_stage"] == "point"
    pointed = _red_px(asked["measurements"]["wrist_picture"])
    result = call(scene, [dict(skill="align", hand=hand, wrist_px=pointed)])[0]["result"]
    assert result["ok"], result["reason"]
    true = np.array(truth(scene)[thing]["board_mm"])
    assert np.linalg.norm(_jaw_middle(state, scene, hand)[:2] - true[:2]) < 8
    assert np.linalg.norm(np.array(result["measurements"]["thing_board_mm"][:2]) - true[:2]) < 8


# -- changes (eval digest, fix 1): what moved on the table since a reference picture ---------------------

def _two_thing_scene(tmp_path):
    scene = tmp_path / "two.json"
    scene.write_text(json.dumps(dict(note="a cube and a tile", objects=[
        dict(id="cube", shape="box", size_mm=[30, 30, 30], board_mm=[60, -60], yaw_deg=0, mass_g=40, rgba=".8 .2 .2 1"),
        dict(id="tile", shape="box", size_mm=[70, 42, 16], board_mm=[-60, -120], yaw_deg=10, mass_g=35,
             rgba=".15 .3 .85 1")])))
    return str(scene)


def _bench_command(tmp_path, scene, *argv, fresh=False):
    return real_bench.main(["--twin", "--scene", scene, "--twin-state", str(tmp_path / "twin"),
                            *(["--fresh"] if fresh else []), *argv])


def test_changes_finds_a_nudged_thing_and_how_far_it_moved(bench, tmp_path):
    call, truth = bench
    scene = _two_thing_scene(tmp_path)
    _bench_command(tmp_path, scene, "state", fresh=True)
    assert _bench_command(tmp_path, scene, "changes", "--mark", "start")["marked"] == "start"
    before = truth(scene)
    log = call(scene, [dict(skill="nudge", hand="right", xyz_mm=[60, -60, 0], size_mm=30, dx_mm=40, dy_mm=0)])
    assert log[0]["result"]["ok"], log[0]["result"]["reason"]
    _bench_command(tmp_path, scene, "fold")                          # arms out of the way before looking
    after = truth(scene)
    moved = np.subtract(after["cube"]["board_mm"], before["cube"]["board_mm"])[:2]
    assert np.linalg.norm(moved) > 20 and np.allclose(after["tile"]["board_mm"], before["tile"]["board_mm"], atol=1)
    out = _bench_command(tmp_path, scene, "changes", "--since", "start")
    assert out["changed"] == 1                                       # the cube; not the tile, the arm or shadows
    region = out["regions"][0]
    middle = (np.array(before["cube"]["board_mm"][:2]) + np.array(after["cube"]["board_mm"][:2])) / 2
    assert np.linalg.norm(np.array(region["centre_board_mm"]) - middle) < 40
    assert region["moved_mm"] is not None and np.linalg.norm(np.array(region["moved_mm"]) - moved) < 10


@pytest.mark.parametrize("hand, point", [("left", [-120, -40, 0]), ("right", [150, -40, 0])])
def test_changes_ignores_an_arm_and_its_shadow(bench, tmp_path, hand, point):
    call, _ = bench
    scene = _two_thing_scene(tmp_path)
    _bench_command(tmp_path, scene, "state", fresh=True)
    _bench_command(tmp_path, scene, "changes", "--mark", "before")
    log = call(scene, [dict(skill="move_to", hand=hand, xyz_mm=point, height_mm=0, above_mm=80, transit=True)])
    assert log[0]["result"]["ok"], log[0]["result"]["reason"]
    out = _bench_command(tmp_path, scene, "changes", "--since", "before")
    assert out["changed"] == 0, out["regions"]


def test_changes_compares_with_the_reset_twin_else_asks_for_a_mark(bench, tmp_path, capsys):
    """A reset twin saves the mark "start" (a first-time run-time model had nothing to compare with); with no
    mark and no look, changes asks for one."""
    scene = _two_thing_scene(tmp_path)
    out = _bench_command(tmp_path, scene, "changes", fresh=True)
    assert out["since"].startswith("mark start") and out["changed"] == 0
    for marked in (tmp_path / "runs" / "real").glob("*-mark-*"):
        shutil.rmtree(marked)
    with pytest.raises(ValueError, match="mark the table first"):
        _bench_command(tmp_path, scene, "changes")


# -- step 8: two arms. The paired keep-out, and hold_between (feel for the thing from both sides) ------------

HOLD_THINGS = {"toy": dict(shape="box", size_mm=[90, 80, 100], mass_g=60, friction="1.2 .01 .0002", rgba=".85 .5 .2 1"),
               "box": dict(shape="box", size_mm=[140, 90, 50], mass_g=120, rgba=".9 .85 .3 1"),
               "board": dict(shape="box", size_mm=[150, 110, 22], mass_g=250, rgba=".2 .45 .7 1")}


def _hold_scene(tmp_path, thing, at):
    scene = tmp_path / f"hold-{thing}.json"
    scene.write_text(json.dumps(dict(note=thing, objects=[dict(id=thing, board_mm=at, yaw_deg=0, **HOLD_THINGS[thing])])))
    return str(scene)


def _hold_call(thing, at, axis_deg, **extra):
    size = HOLD_THINGS[thing]["size_mm"]
    th = np.radians(axis_deg)
    width = min(size[0] / max(abs(np.cos(th)), 1e-6), size[1] / max(abs(np.sin(th)), 1e-6))   # its extent on the axis
    return dict(skill="hold_between", xyz_mm=[*at, 0], height_mm=size[2], width_mm=width, axis_deg=axis_deg, **extra)


def test_together_refuses_moves_that_bring_the_arms_close(bench, tmp_path):
    call, _ = bench
    scene = _two_thing_scene(tmp_path)
    log = call(scene, [dict(skill="together", calls=[
        dict(skill="move_to", hand="left", xyz_mm=[20, -160, 0], height_mm=0, above_mm=80),
        dict(skill="move_to", hand="right", xyz_mm=[50, -160, 0], height_mm=0, above_mm=80)])], fresh=True)
    result = log[0]["result"]
    assert not result["ok"] and "Not moved" in result["reason"] and result["status"] == "refused"
    log = call(scene, [dict(skill="together", calls=[
        dict(skill="move_to", hand="left", xyz_mm=[-120, -60, 0], height_mm=0, above_mm=80),
        dict(skill="move_to", hand="right", xyz_mm=[160, -60, 0], height_mm=0, above_mm=80)])])
    assert log[0]["result"]["ok"], log[0]["result"]["reason"]


@pytest.mark.parametrize("thing, at, axis_deg", [("toy", [40, -100], 0), ("toy", [20, -120], -20),
                                                 ("box", [40, -100], 0), ("box", [0, -80], -10)])
def test_hold_between_lifts_a_thing_held_between_the_hands(bench, tmp_path, thing, at, axis_deg):
    """The step 8 gate in the twin (2026-12-14): an otter-sized soft toy and a tissue-box-sized box at several
    angles; every ok must be a real lift."""
    call, truth = bench
    scene = _hold_scene(tmp_path, thing, at)
    rest = truth(scene)[thing]["height_mm"] if False else HOLD_THINGS[thing]["size_mm"][2] / 2
    log = call(scene, [_hold_call(thing, at, axis_deg)], fresh=True)
    result = log[-1]["result"]
    assert result["ok"], result["reason"]
    assert truth(scene)[thing]["height_mm"] > rest + 25                     # it really came up
    assert set(result["measurements"]["felt_at_mm"]) == {"left", "right"}


def test_hold_between_never_claims_a_board_it_could_not_lift(bench, tmp_path):
    """The 250 g, 22 mm board slips between the pointed jaw tips in the twin: an honest missed, never an ok."""
    call, truth = bench
    scene = _hold_scene(tmp_path, "board", [40, -100])
    log = call(scene, [_hold_call("board", [40, -100], 0)], fresh=True)
    result = log[-1]["result"]
    lifted = truth(scene)["board"]["height_mm"] > 11 + 25
    assert result["ok"] == lifted, (result["reason"], lifted)
    if not result["ok"]:
        assert result["reason"].split(":")[0] in {"missed", "hold_unconfirmed"}


def test_hold_between_refuses_crossed_hands_before_moving(bench, tmp_path):
    call, _ = bench
    scene = _hold_scene(tmp_path, "toy", [40, -100])
    log = call(scene, [_hold_call("toy", [40, -100], 0, hands=["right", "left"])], fresh=True)
    result = log[-1]["result"]
    assert not result["ok"] and "Not moved" in result["reason"] and result["status"] == "refused"


# -- two_hand_grasp (2026-12-15): a hold claimed only on what the arms measure ----------------------------------

def _two_hand_call(thing, at, axis_deg, **extra):
    """two_hand_grasp across one of the hold things: its extent along axis_deg is the span between the hands."""
    hold = _hold_call(thing, at, axis_deg)
    return dict(skill="two_hand_grasp", xyz_mm=hold["xyz_mm"], height_mm=hold["height_mm"], span_mm=hold["width_mm"],
                axis_deg=axis_deg, **extra)


@pytest.mark.parametrize("thing, at, axis_deg", [("toy", [40, -100], 0), ("toy", [20, -120], -20),
                                                 ("box", [40, -100], 0), ("box", [0, -80], -10)])
def test_two_hand_grasp_lifts_and_confirms_a_thing_held_between_the_hands(bench, tmp_path, thing, at, axis_deg):
    """The generality gate in the twin: both hands, two things, several angles, every ok a real lift. The old check
    (each hand's whole tip error after the lift between 4 and 40 mm) called all four of these lifts missed."""
    call, truth = bench
    scene = _hold_scene(tmp_path, thing, at)
    result = call(scene, [_two_hand_call(thing, at, axis_deg)], fresh=True)[-1]["result"]
    assert result["ok"], result["reason"]
    height = HOLD_THINGS[thing]["size_mm"][2]
    assert truth(scene)[thing]["height_mm"] > height / 2 + 25                   # it really came up
    m = result["measurements"]
    assert min(m["pressing_after_lift_mm"].values()) >= 5 and min(m["jaw_tip_height_mm"].values()) > height


BLOCK = dict(id="block", shape="box", size_mm=[30, 60, 40], board_mm=[136, -150], yaw_deg=0, mass_g=400, rgba=".3 .3 .3 1")
HEAVY = dict(id="heavy", shape="box", size_mm=[140, 90, 50], board_mm=[40, -100], yaw_deg=0, mass_g=3000, rgba=".3 .3 .3 1")
LEFT_DOWN = {   # each case: the things on the table (a hold thing at a point, or a whole object), the call, the thing
    "the board": ([("board", [40, -100])], dict(xyz_mm=[40, -100, 0], height_mm=22, span_mm=150), "board"),
    "a box too heavy to lift": ([HEAVY], dict(xyz_mm=[40, -100, 0], height_mm=50, span_mm=140), "heavy"),
    "the board, a heavy block against one end": ([("board", [45, -150]), BLOCK],
                                                 dict(xyz_mm=[45, -150, 0], height_mm=22, span_mm=150), "board"),
    "bare table": ([], dict(xyz_mm=[40, -100, 0], height_mm=50, span_mm=100), None)}


@pytest.mark.parametrize("case", list(LEFT_DOWN))
def test_two_hand_grasp_never_claims_a_thing_it_did_not_lift(bench, tmp_path, case):
    """Each of these returned ok with the thing still down under the old check (twin, 2026-12-15): a hand stopped
    by something other than the thing, hands sliding up a thing too heavy to lift, or hands lagging in free air
    once the thing fell away all read as a hold. ok must mean it came up; else missed or hold_unconfirmed."""
    call, truth = bench
    things, extra, thing = LEFT_DOWN[case]
    objects = [dict(id=t[0], board_mm=t[1], yaw_deg=0, **HOLD_THINGS[t[0]]) if isinstance(t, tuple) else t for t in things]
    scene = tmp_path / "scene.json"
    scene.write_text(json.dumps(dict(note=case, objects=objects)))
    result = call(str(scene), [dict(skill="two_hand_grasp", **extra)], fresh=True)[-1]["result"]
    rest = next((o["size_mm"][2] / 2 for o in objects if o["id"] == thing), None)
    lifted = thing is not None and truth(str(scene))[thing]["height_mm"] > rest + 25
    assert result["ok"] == lifted, (result["reason"], result["measurements"].get("pressing_after_lift_mm"))
    if not result["ok"]:
        assert result["reason"].split(":")[0] in {"missed", "hold_unconfirmed"}, result["reason"]
