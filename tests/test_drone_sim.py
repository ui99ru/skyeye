"""Target kinematics invariants (iteration S1 DoD).

Reproducible scenarios, world coordinates, constant speed/altitude in level
flight, and turn radius never tighter than the profile minimum.
"""

import numpy as np
import pytest

from skyeye.simulation.target_sim import (
    CRUISE_WING,
    PROFILES,
    SWIFT,
    Arc,
    Straight,
    TargetSim,
    ragged_pass,
    straight_pass,
    weave_pass,
)


def test_profiles_registry():
    assert set(PROFILES) == {"slow_trainer", "cruise_wing", "high_perf"}
    for name, p in PROFILES.items():
        assert p.name == name
        assert p.speed_mps > 0 and p.min_turn_radius_m > 0


@pytest.mark.parametrize("profile", list(PROFILES.values()))
def test_speed_constant_on_straight_pass(profile):
    arr = straight_pass(profile, closest_m=30.0).as_arrays()
    speeds = np.linalg.norm(arr["velocity"], axis=1)
    assert np.allclose(speeds, profile.speed_mps, atol=1e-9)


@pytest.mark.parametrize("profile", list(PROFILES.values()))
def test_level_flight_constant_altitude(profile):
    arr = weave_pass(profile, closest_m=30.0).as_arrays()
    alt = arr["position"][:, 2]
    assert np.allclose(alt, profile.altitude_m, atol=1e-9)


def test_velocity_follows_heading():
    # bearing 0 -> closest point due north, target crosses toward east
    arr = straight_pass(CRUISE_WING, closest_m=30.0, bearing_deg=0.0).as_arrays()
    v0 = arr["velocity"][0]
    assert np.isclose(v0[0], CRUISE_WING.speed_mps, atol=1e-6)  # east
    assert np.isclose(v0[1], 0.0, atol=1e-6)                    # no north
    assert np.isclose(v0[2], 0.0, atol=1e-9)                    # level


def test_closest_approach_matches_request():
    arr = straight_pass(CRUISE_WING, closest_m=30.0, bearing_deg=0.0, pre_s=2.0,
                        post_s=2.0).as_arrays()
    horiz = np.hypot(arr["position"][:, 0], arr["position"][:, 1])
    # grid may miss the exact closest instant by up to v*dt
    assert horiz.min() == pytest.approx(30.0, abs=CRUISE_WING.speed_mps / 60.0)


def test_arc_radius_clamped_to_minimum():
    v = CRUISE_WING.speed_mps
    # request tighter than the 10 m minimum -> clamped up to 10 m
    sim = TargetSim(CRUISE_WING, np.zeros(3), 0.0, [Arc(turn_deg=90, radius_m=1.0)])
    _, omega = sim._build_timeline()[0]
    assert v / abs(omega) == pytest.approx(CRUISE_WING.min_turn_radius_m)
    # request looser than minimum -> honoured
    sim2 = TargetSim(CRUISE_WING, np.zeros(3), 0.0, [Arc(turn_deg=90, radius_m=20.0)])
    _, omega2 = sim2._build_timeline()[0]
    assert v / abs(omega2) == pytest.approx(20.0)


def test_arc_sign_turns_correct_way():
    # heading is azimuth CW from north: +turn = right turn -> heading rises.
    sim = TargetSim(CRUISE_WING, np.zeros(3), 0.0, [Arc(turn_deg=90)], dt=1 / 240)
    headings = sim.as_arrays()["heading_rad"]
    assert headings[-1] > headings[0]  # right turn raises azimuth
    sim_l = TargetSim(CRUISE_WING, np.zeros(3), 0.0, [Arc(turn_deg=-90)], dt=1 / 240)
    headings_l = sim_l.as_arrays()["heading_rad"]
    assert headings_l[-1] < headings_l[0]  # left turn lowers azimuth


def test_geometric_turn_radius():
    # 180 deg arc -> start and end separated by ~one diameter
    sim = TargetSim(CRUISE_WING, np.zeros(3), 0.0, [Arc(turn_deg=180, radius_m=15.0)],
                    dt=1 / 480)
    pos = sim.as_arrays()["position"]
    diameter = np.linalg.norm(pos[-1] - pos[0])
    assert diameter == pytest.approx(2 * 15.0, rel=0.03)


def test_seed_reproducibility():
    segs = [Straight(length_m=100.0)]
    a = TargetSim(CRUISE_WING, np.zeros(3), 0.0, segs, jitter_deg=5.0, seed=42).as_arrays()
    b = TargetSim(CRUISE_WING, np.zeros(3), 0.0, segs, jitter_deg=5.0, seed=42).as_arrays()
    c = TargetSim(CRUISE_WING, np.zeros(3), 0.0, segs, jitter_deg=5.0, seed=7).as_arrays()
    assert np.array_equal(a["heading_rad"], b["heading_rad"])
    assert not np.array_equal(a["heading_rad"], c["heading_rad"])


def test_no_jitter_is_deterministic_straight_line():
    sim = TargetSim(CRUISE_WING, np.zeros(3), 0.0, [Straight(length_m=50.0)])
    headings = sim.as_arrays()["heading_rad"]
    assert np.allclose(headings, 0.0, atol=1e-12)


def test_swift_ragged_pass_constant_speed_and_seeded():
    # swift-like erratic pass: constant speed, level, reproducible by seed
    a = ragged_pass(SWIFT, closest_m=30.0, seed=1).as_arrays()
    b = ragged_pass(SWIFT, closest_m=30.0, seed=1).as_arrays()
    c = ragged_pass(SWIFT, closest_m=30.0, seed=2).as_arrays()
    assert np.allclose(np.linalg.norm(a["velocity"], axis=1), SWIFT.speed_mps, atol=1e-9)
    assert np.allclose(a["position"][:, 2], SWIFT.altitude_m, atol=1e-9)
    assert np.array_equal(a["heading_rad"], b["heading_rad"])       # seeded
    assert not np.array_equal(a["heading_rad"], c["heading_rad"])
    # heading actually wanders (erratic), unlike a straight pass
    assert a["heading_rad"].std() > 0.1
