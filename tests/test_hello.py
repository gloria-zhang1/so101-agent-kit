"""`./so101 hello`: the arms' hello world (harness/hello.py)."""
import types

import numpy as np
import pytest

from harness import hello


def test_the_heart_half_runs_from_the_notch_to_the_point_evenly():
    half = hello.heart_half(40)
    assert np.allclose(half[0], [0, 5], atol=1e-6) and np.allclose(half[-1], [0, -17], atol=1e-6)
    assert (half[:, 0] >= -1e-9).all()
    legs = np.linalg.norm(np.diff(half, axis=0), axis=1)
    assert legs.max() / legs.min() < 1.05


def test_both_arms_swing_the_same_way_across_the_table():
    """Same world direction, so the gap between the arms stays about the same while they dance."""
    from harness.real_twin import RAISED
    from motion import real_arm
    arms = [types.SimpleNamespace(hand=hand, wave=types.SimpleNamespace(RAISED=RAISED),
                                  frames=real_arm.Frames(hand)) for hand in ("left", "right")]
    order, across = hello.order_across(arms)
    assert [arm.hand for arm in order] == ["left", "right"]
    swings = []
    for arm in order:
        sign = hello._pan_sign(arm, across)
        q = {**RAISED, "wrist_roll": 0.0}
        ends = [real_arm.arm_points_board(arm.hand, [{**q, "shoulder_pan": sign * pan}.get(j, 0.0)
                                                     for j in real_arm.ARM])[-1] for pan in (0.0, hello.PAN_DEG)]
        swings.append(ends[1] - ends[0])
    assert swings[0] @ across > 0 and swings[1] @ across > 0


def test_the_real_arms_need_a_person_to_start_it():
    station = types.SimpleNamespace(kind="real")
    args = types.SimpleNamespace(yes=False)
    with pytest.raises(hello.Refused, match="Nothing moved"):
        hello._consent(station, args, ["left", "right"])   # pytest's stdin is not a terminal
    hello._consent(station, types.SimpleNamespace(yes=True), ["left"])
    hello._consent(types.SimpleNamespace(kind="twin"), args, ["left"])


@pytest.mark.mujoco
def test_hello_in_the_twin_dances_draws_a_heart_and_never_touches(tmp_path, monkeypatch, capsys):
    """Both arms dance, draw the heart as a relay, meet at its top and bottom, and fold; no arm ever touches
    the other arm or the tower."""
    from harness import real_bench, real_twin
    monkeypatch.setattr(hello, "TWIN_STATE", tmp_path / "twin-hello")
    touched = set()
    step = real_twin.Twin.step

    def watched(twin, seconds):
        step(twin, seconds)
        for c in twin.data.contact[:twin.data.ncon]:
            pair = {twin._label(c.geom1), twin._label(c.geom2)}
            if pair in ({"left", "right"}, {"left", "tower"}, {"right", "tower"}):
                touched.add(tuple(sorted(pair)))

    monkeypatch.setattr(real_twin.Twin, "step", watched)
    out = real_bench.main(["hello", "--twin", "--no-video"])
    printed = capsys.readouterr().out
    assert out["ok"] and out["heart"], printed
    assert "danced" in printed and "drew a heart" in printed and "folded" in printed
    assert out["halves_meet_mm"]["top"] < 8 and out["halves_meet_mm"]["bottom"] < 8
    assert not touched
    after = real_bench.main(["--twin", "--twin-state", str(tmp_path / "twin-hello"), "state"])
    assert all(arm["folded"] and not arm["motors_on"] for arm in after.values())


@pytest.mark.mujoco
def test_one_arm_only_dances(tmp_path, monkeypatch, capsys):
    from harness import real_bench
    monkeypatch.setattr(hello, "TWIN_STATE", tmp_path / "twin-hello")
    out = real_bench.main(["hello", "--twin", "--no-video", "--hand", "right"])
    assert out["ok"] and not out["heart"]
    assert "right arm switched on" in capsys.readouterr().out


def test_the_first_dance_keeps_to_the_approved_limits():
    """Before the station is measured: base turn 20, wrist bend 30, wrist twist 60, a small bow (the owner's
    approval 2026-12-16), around the raised pose, at 30 degrees a second."""
    from harness.real_twin import RAISED
    arm = types.SimpleNamespace(hand="left", wave=types.SimpleNamespace(RAISED=RAISED),
                                start={"shoulder_pan": 1.5, "wrist_roll": -2.0})
    steps = hello.dance([arm], None, hello.ALONE)
    goals = [step["left"] for step in steps]
    assert max(abs(g["shoulder_pan"] - 1.5) for g in goals) <= 20
    assert max(abs(g["wrist_flex"] - RAISED["wrist_flex"]) for g in goals) <= 30
    assert max(abs(g["wrist_roll"] + 2.0) for g in goals) <= 60
    assert max(g["shoulder_lift"] - RAISED["shoulder_lift"] for g in goals) <= 10
    assert all(g["elbow_flex"] == RAISED["elbow_flex"] for g in goals)
    assert hello.ALONE_SPEED_DEG_S == 30


def test_an_unmeasured_real_station_gets_the_dance_only(monkeypatch):
    station = types.SimpleNamespace(kind="real", backend=types.SimpleNamespace(motors_only=False))
    args = types.SimpleNamespace(dance_only=False)
    unmeasured = types.SimpleNamespace(problems=lambda real=True: ["calibration.json is an example"],
                                       motor_problems=lambda: [])
    monkeypatch.setattr(hello.stations, "current", lambda: unmeasured)
    assert hello.dance_only(station, args) and station.backend.motors_only
    no_ports = types.SimpleNamespace(problems=lambda real=True: ["x"], motor_problems=lambda: ["The left arm's port is still the placeholder."])
    monkeypatch.setattr(hello.stations, "current", lambda: no_ports)
    with pytest.raises(hello.Refused, match="placeholder"):
        hello.dance_only(station, args)
    measured = types.SimpleNamespace(problems=lambda real=True: [], motor_problems=lambda: [])
    monkeypatch.setattr(hello.stations, "current", lambda: measured)
    station.backend.motors_only = False
    assert not hello.dance_only(station, args) and not station.backend.motors_only


@pytest.mark.mujoco
def test_the_first_dance_moves_one_arm_at_a_time_and_never_touches(tmp_path, monkeypatch, capsys):
    from harness import real_bench, real_twin
    monkeypatch.setattr(hello, "TWIN_STATE", tmp_path / "twin-hello")
    touched, both_up = set(), []
    step = real_twin.Twin.step

    def up(twin, hand):
        q = twin.present(hand)
        return any(abs(q[j] - v) > real_twin.FOLDED_WINDOW[j] for j, v in real_twin.FOLDED.items())

    def watched(twin, seconds):
        step(twin, seconds)
        for c in twin.data.contact[:twin.data.ncon]:
            pair = {twin._label(c.geom1), twin._label(c.geom2)}
            if pair in ({"left", "right"}, {"left", "tower"}, {"right", "tower"}):
                touched.add(tuple(sorted(pair)))
        if up(twin, "left") and up(twin, "right"):
            both_up.append(round(float(twin.data.time), 2))

    monkeypatch.setattr(real_twin.Twin, "step", watched)
    out = real_bench.main(["hello", "--twin", "--no-video", "--dance-only"])
    printed = capsys.readouterr().out
    assert out["ok"] and out["dance_only"] and not out["heart"], printed
    assert printed.count("danced (14 moves), folded, motors off") == 2
    assert not touched and not both_up


def test_the_motor_bus_takes_an_unmeasured_station_only_for_the_dance(monkeypatch):
    from motion import lerobot_arm
    arms = {"left": types.SimpleNamespace(port="/dev/a", lerobot_id="l"), "right": types.SimpleNamespace(port="/dev/b", lerobot_id="r")}
    unmeasured = types.SimpleNamespace(problems=lambda real=True: ["calibration.json is an example"],
                                       motor_problems=lambda: [], arms=arms, folder="station")
    monkeypatch.setattr(lerobot_arm.stations, "current", lambda: unmeasured)
    with pytest.raises(RuntimeError, match="example"):
        lerobot_arm.arms()
    assert lerobot_arm.arms(motors_only=True) == {"left": ("/dev/a", "l"), "right": ("/dev/b", "r")}
