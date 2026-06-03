"""Full mission + operability map (iteration S5b)."""

import pytest

from skyeye.platform.control import operability_sweep, run_mission
from skyeye.simulation.target_sim import PROFILES


def test_invalid_law_raises():
    with pytest.raises(ValueError):
        run_mission(PROFILES["cruise_wing"], law="bang-bang")


def test_mission_acquires_and_holds_cruise_30m():
    r = run_mission(PROFILES["cruise_wing"], law="pbvs", closest_m=30.0, noise=True, seed=0)
    assert r.acquired
    assert r.acquisition_time_s is not None and r.acquisition_time_s < 2.0
    assert r.in_frame_fraction > 0.90
    assert r.alert_raised_ever            # drone class -> ALERT
    assert r.final_state in ("TRACK", "ALERT")


def test_reacquire_times_within_budget():
    # any loss that occurs must be reacquired in under 2 s (brief metric)
    r = run_mission(PROFILES["cruise_wing"], law="pbvs", closest_m=30.0,
                    lost_timeout_s=2.0, noise=True, seed=0)
    assert all(t < 2.0 for t in r.reacquire_times_s)


def test_operability_sweep_shape_and_centre_passes():
    profiles = [PROFILES["cruise_wing"], PROFILES["slow_trainer"]]
    distances = [30, 40]
    bearings = [-20, 0, 20]
    cells = operability_sweep(profiles, distances, bearings, law="pbvs", seed=0)
    assert len(cells) == 2 * 2 * 3
    # the easy centre of the envelope should hold for both profiles
    for name in ("cruise_wing", "slow_trainer"):
        centre = next(c for c in cells
                      if c.profile == name and c.closest_m == 30 and c.bearing_deg == 0)
        assert centre.passed


def test_straight_pass_holds_full_envelope():
    # non-manoeuvring targets: PBVS + CV lead holds the whole envelope
    cells = operability_sweep(list(PROFILES.values()), [20, 30, 50], [-20, 0, 20],
                              law="pbvs", scenario="straight", seed=0)
    assert all(c.passed for c in cells)


def test_weave_discriminates_envelope():
    # evasive manoeuvres break the constant-velocity lead for the fast profiles:
    # the map must discriminate (some hold, some break)
    cells = operability_sweep([PROFILES["cruise_wing"], PROFILES["high_perf"]],
                              [20, 30, 50], [-20, 0, 20],
                              law="pbvs", scenario="weave", seed=0)
    passed = [c.passed for c in cells]
    assert any(passed) and not all(passed)
