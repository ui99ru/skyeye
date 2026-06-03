"""Error budget + hit probability (brief §7, §11).

The assumed §7 sigmas put the single-shot probability well below the §11 targets
(range accuracy is the bottleneck), so these tests assert the *structure* — RSS
combination, the rangefinder gain, monotonicity, profile ordering — not absolute
hit rates that depend on the still-assumed journal values.
"""

import pytest

from skyeye.firing.ballistics import BallisticsParams
from skyeye.firing.error_budget import ErrorSources, hit_probability, p_hit, rss
from skyeye.params import load_params
from skyeye.simulation.target_sim import CRUISE_WING, HIGH_PERF, SLOW_TRAINER


def _bp():
    return BallisticsParams()


def test_rss_combines_independent():
    src = ErrorSources(centroid_m=3.0, range_pos_m=4.0, kalman_pred_m=0.0,
                       gimbal_point_m=0.0, dispersion_m=0.0, wind_m=0.0)
    assert rss(src) == pytest.approx(5.0)


def test_p_hit_limits_and_monotonic():
    assert p_hit(0.0, 0.5) == 1.0           # no spread -> certain hit
    assert p_hit(1e6, 0.5) == pytest.approx(0.0, abs=1e-6)
    assert p_hit(0.5, 0.5) > p_hit(1.0, 0.5)  # tighter group -> higher probability


def test_rangefinder_improves_probability():
    bp, p = _bp(), load_params()
    with_rf = hit_probability(30.0, CRUISE_WING, bp, params=p, with_rangefinder=True)
    without = hit_probability(30.0, CRUISE_WING, bp, params=p, with_rangefinder=False)
    assert with_rf > without


def test_ordering_and_distance_falloff():
    bp, p = _bp(), load_params()
    # bigger/slower target is easier at the same range
    for d in (20.0, 30.0, 40.0):
        s = hit_probability(d, SLOW_TRAINER, bp, params=p)
        c = hit_probability(d, CRUISE_WING, bp, params=p)
        h = hit_probability(d, HIGH_PERF, bp, params=p)
        assert s > c > h
    # closer is easier for a fixed profile
    assert (hit_probability(20.0, CRUISE_WING, bp, params=p)
            > hit_probability(40.0, CRUISE_WING, bp, params=p))


def test_probability_in_unit_interval():
    bp, p = _bp(), load_params()
    for d in (20.0, 30.0, 40.0, 50.0):
        v = hit_probability(d, CRUISE_WING, bp, params=p)
        assert 0.0 <= v <= 1.0
