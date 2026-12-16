"""Points in a skill call are checked before anything moves, with a reason the run-time model can act on."""
import pytest

from harness.real_bench import _check_points


@pytest.mark.parametrize("call, words", [
    (dict(skill="grasp", xyz_mm=[-40, -45], height_mm=22), "xyz_mm must be 3 numbers"),
    (dict(skill="move_to", px=[320]), "px must be 2 numbers"),
    (dict(skill="carry", px=[300, 200], to_xyz_mm="here"), "to_xyz_mm must be 3 numbers"),
    (dict(skill="path", points=[dict(xyz_mm=[1, 2, 3]), dict(px=[1, 2, 3])]), "px must be 2 numbers"),
    (dict(skill="together", calls=[dict(hand="left", xyz_mm=[0, 0, True])]), "xyz_mm must be 3 numbers"),
])
def test_a_point_of_the_wrong_size_is_refused_plainly(call, words):
    with pytest.raises(ValueError, match=words):
        _check_points(call)


def test_good_points_pass():
    _check_points(dict(skill="grasp", xyz_mm=[-40.0, -45, 0], height_mm=22))
    _check_points(dict(skill="path", points=[dict(px=[300, 200], height_mm=10), dict(xyz_mm=[1, 2, 3])]))


@pytest.mark.mujoco
def test_a_batch_with_a_bad_point_moves_nothing_and_a_reset_twin_has_a_reference(tmp_path, capsys):
    """A first-time run-time model sent xyz_mm as [x, y]: the call was refused, but the arm had already been
    switched on and raised. And `changes` had nothing to compare with until the table was marked."""
    import json
    from harness import real_bench
    state = ["--twin", "--twin-state", str(tmp_path / "twin")]
    real_bench.main([*state, "--fresh", "state"])
    calls = [dict(skill="hover", hand="left", xyz_mm=[-40, -45, 0], height_mm=22), dict(skill="grasp", hand="left", xyz_mm=[-40, -45])]
    log = real_bench.main([*state, "run", "--calls", json.dumps(calls)])
    assert log[0]["result"]["status"] == "refused" and "call 2" in log[0]["result"]["reason"]
    after = real_bench.main([*state, "state"])
    assert all(arm["folded"] and not arm["motors_on"] for arm in after.values())
    capsys.readouterr()
    found = real_bench.main([*state, "changes"])
    assert found["since"].startswith("mark start") and found["changed"] == 0
