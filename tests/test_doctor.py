"""`./so101 doctor`: what this machine can run, without moving anything or opening a camera."""
import pytest

from harness import doctor
from world import station


@pytest.fixture
def example_station():
    station.use(station.EXAMPLE)
    yield station.current()
    station.use(None)


def test_the_example_station_is_ready_for_the_twin_but_not_the_real_arms(example_station):
    report = doctor.check()
    assert report["ready"]["twin"]["ok"], report["ready"]["twin"]["why"]
    why = " ".join(report["ready"]["real_arms"]["why"])
    assert not report["ready"]["real_arms"]["ok"]
    assert "no station of your own" in why and "placeholder" in why and "example" in why
    assert report["station"]["arms"] == ["left", "right"] and "tower" in report["station"]["cameras"]


def test_a_missing_package_says_how_to_install_it(example_station, monkeypatch):
    real = doctor._version
    monkeypatch.setattr(doctor, "_version", lambda module: (None, "ModuleNotFoundError") if module == "mujoco" else real(module))
    report = doctor.check()
    assert not report["ready"]["twin"]["ok"]
    assert "mujoco" in report["ready"]["twin"]["why"][0] and "requirements.txt" in report["ready"]["twin"]["why"][0]
    assert report["packages"]["mujoco"]["install"] == "pip install mujoco"


def test_the_report_prints(example_station, capsys):
    doctor.main([])
    out = capsys.readouterr().out
    assert "Ready for" in out and "the twin" in out and "the real arms" in out
