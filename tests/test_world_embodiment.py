"""The embodiment card: the robot's description of its own body, for the planner."""

import json

import pytest


from sim_assets import live_sim
from harness.contracts import HANDS
from motion.arm_index import ArmIndex
from sim_assets.mujoco_station import JOINTS
from world.embodiment import embodiment_card
from world.reach_map import ReachMap, bare_station_model


pytestmark = pytest.mark.mujoco


@pytest.fixture(scope="module")
def model():
    return bare_station_model()


@pytest.fixture(scope="module")
def card(model):
    return embodiment_card(model)


def test_card_is_plain_json(card):
    text = json.dumps(card, allow_nan=False)
    assert json.loads(text) == card
    assert card["frame"] == "station" and card["units"]["length"] == "mm"
    assert card["table_top_z_mm"] == -10.0


def test_card_describes_both_hands_from_the_model(card, model):
    assert set(card["hands"]) == set(HANDS)
    for hand, sign in zip(HANDS, (-1, 1)):
        entry = card["hands"][hand]
        assert entry["base_mm"] == pytest.approx([sign*105, 0, 10], abs=.01)
        assert entry["shoulder_pan_axis_mm"][0] == pytest.approx(sign*105, abs=.01)
        assert list(entry["joint_ranges_deg"]) == list(JOINTS)
        assert entry["joint_ranges_deg"]["shoulder_pan"] == pytest.approx([-110, 110], abs=.1)
        closed, opened = ArmIndex(model, hand).jaw_gap_limits()
        jaw = entry["jaw_gap_mm"]
        assert (jaw["closed"], jaw["open"]) == (round(1000*closed, 1), round(1000*opened, 1))
        assert 2 < jaw["closed"] < 4 and 125 < jaw["open"] < 140
        assert jaw["usable_jaw_deg"] == 50 and 75 < jaw["usable_from_above"] < 90
        assert isinstance(entry["contact_surfaces"], list)
        offsets = entry["site_to_fingertips"]
        assert set(offsets) == {"closed", "ready", "open"}
        assert offsets["ready"]["gap_mm"] == pytest.approx(47.6, abs=1)
        assert abs(offsets["ready"]["forward_mm"]) < 10


def test_motion_limits_come_from_the_command_layer(card):
    limits = card["motion_limits"]
    assert limits["max_speed_mm_s"] == live_sim.MAX_SPEED_MM_S
    assert limits["max_travel_mm_per_command"] == live_sim.MAX_TRAVEL_MM
    assert limits["max_command_s"] == live_sim.MAX_HORIZON_S
    assert limits["max_wrist_speed_deg_s"] == live_sim.MAX_WRIST_SPEED_DEG_S
    assert limits["max_wrist_travel_deg_per_command"] == live_sim.MAX_WRIST_TRAVEL_DEG


def test_payload_is_a_labelled_sim_estimate(card):
    for hand in HANDS:
        payload = card["hands"][hand]["payload"]
        assert payload["source"] == "sim estimate"
        assert payload["kg"] == min(payload["lift_limited_kg"], payload["grip_limited_kg"])
        assert 0 < payload["lift_limited_worst_kg"] <= payload["lift_limited_kg"] <= payload["lift_limited_median_kg"]
        assert payload["poses"] > 100 and payload["squeeze_n"] > 0
        assert .1 < payload["kg"] < 5


def test_notes_explain_the_pointing_limit(card):
    notes = " ".join(card["notes"])
    assert "vertical plane" in notes and "straight down" in notes
    assert "simulation estimate" in notes
    assert card["source"].startswith("sim estimate")


def test_notes_describe_wrist_roll_usable_jaw_and_palm(card):
    notes = " ".join(card["notes"])
    assert "Wrist roll runs from about -157 to +163 degrees" in notes
    # The model's roll range spans 320 degrees, so 40 are out of reach.
    assert "40 degree gap around 183 degrees" in notes and "do not accept wrist-roll commands yet" in notes
    assert "can use only about 81 mm" in notes and "50 degree jaw angle" in notes
    assert "57 x 20 mm" in notes and "tilted about 25 degrees" in notes
    assert "image rotates with wrist roll" in notes


def test_contact_surfaces_come_from_the_skills_layer_when_present(model, monkeypatch):
    import world.embodiment as embodiment
    monkeypatch.setattr(embodiment, "describe_surfaces",
                        lambda model, hand: [dict(name="fixed jaw back", shape="plate", size_mm=[57, 20],
                                                  rigid=True, notes=f"{hand} hand")])
    card = embodiment.embodiment_card(model, payload_poses=200)
    for hand in HANDS:
        assert card["hands"][hand]["contact_surfaces"][0]["notes"] == f"{hand} hand"
    monkeypatch.setattr(embodiment, "describe_surfaces", None)
    card = embodiment.embodiment_card(model, payload_poses=200)
    assert all(card["hands"][hand]["contact_surfaces"] == [] for hand in HANDS)
    json.dumps(card, allow_nan=False)


@pytest.mark.slow
def test_card_with_reach_summary(model):
    card = embodiment_card(model, ReachMap.load_or_build(model))
    json.dumps(card, allow_nan=False)
    for hand in HANDS:
        assert card["hands"][hand]["reach"]["hand"] == hand
    assert any("other arm folded" in note for note in card["notes"])
