"""Closed-loop tracking and the S4 definition of done (iteration S4e).

DoD: keep the target in the central 50% of the frame >90% of the time, Cruise
Wing at 30 m. Verified for both guidance laws and across all flight profiles.
"""

import pytest

from skyeye.platform.control import run_closed_loop
from skyeye.simulation.target_sim import PROFILES


def test_invalid_law_raises():
    with pytest.raises(ValueError):
        run_closed_loop(PROFILES["cruise_wing"], law="bang-bang")


@pytest.mark.parametrize("law", ["pbvs", "ibvs"])
def test_dod_cruise_wing_30m(law):
    # the S4 definition of done
    r = run_closed_loop(PROFILES["cruise_wing"], law=law, closest_m=30.0,
                        noise=True, seed=0)
    assert r.n_evaluated > 100
    assert r.in_frame_fraction > 0.90


@pytest.mark.parametrize("profile", list(PROFILES.values()))
def test_holds_all_profiles_pbvs(profile):
    r = run_closed_loop(profile, law="pbvs", closest_m=30.0, noise=True, seed=0)
    assert r.in_frame_fraction > 0.90


def test_pbvs_tighter_than_ibvs():
    # aiming straight at the world lead point holds the centre tighter than
    # centring the (latency-delayed) detection in the image plane
    pbvs = run_closed_loop(PROFILES["cruise_wing"], law="pbvs", noise=True, seed=0)
    ibvs = run_closed_loop(PROFILES["cruise_wing"], law="ibvs", noise=True, seed=0)
    assert pbvs.mean_offset_frac < ibvs.mean_offset_frac


def test_noise_free_is_near_perfect():
    r = run_closed_loop(PROFILES["cruise_wing"], law="pbvs", noise=False, seed=0)
    assert r.in_frame_fraction == 1.0
    assert r.max_offset_frac < 0.1
