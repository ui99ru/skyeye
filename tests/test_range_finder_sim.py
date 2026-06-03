"""Rangefinder model invariants (iteration S4a)."""

import numpy as np
import pytest

from skyeye.core.interfaces import RangeFinder
from skyeye.simulation.range_finder_sim import SimRangeFinder


def test_implements_protocol():
    assert isinstance(SimRangeFinder([[0.0, 30.0, 0.0]]), RangeFinder)


def test_exact_range_when_noise_off_and_on_bore():
    # target due north, camera faces north -> on bore
    rf = SimRangeFinder([[0.0, 30.0, 0.0]], error_pct=0.0)
    assert rf.range() == pytest.approx(30.0)


def test_slant_range_includes_altitude():
    rf = SimRangeFinder([[0.0, 30.0, 40.0]], error_pct=0.0, beam_deg=180.0)
    assert rf.range() == pytest.approx(np.hypot(30.0, 40.0))


def test_none_outside_beam():
    # target due east while camera faces north -> 90 deg off bore
    rf = SimRangeFinder([[30.0, 0.0, 0.0]], error_pct=0.0, beam_deg=2.0)
    assert rf.range() is None


def test_none_behind_platform():
    rf = SimRangeFinder([[0.0, -30.0, 0.0]], error_pct=0.0, beam_deg=180.0)
    assert rf.range() is None


def test_none_beyond_max_range():
    rf = SimRangeFinder([[0.0, 100.0, 0.0]], error_pct=0.0, max_range_m=60.0)
    assert rf.range() is None


def test_noise_within_expected_band():
    n = 5000
    targets = np.tile([0.0, 30.0, 0.0], (n, 1))
    rf = SimRangeFinder(targets, error_pct=5.0, seed=1)
    vals = np.array([rf.range() for _ in range(n)])
    # mean ~ true, spread ~ 5% of 30 m = 1.5 m
    assert vals.mean() == pytest.approx(30.0, abs=0.1)
    assert vals.std() == pytest.approx(1.5, rel=0.1)


def test_seed_reproducibility():
    targets = np.tile([0.0, 30.0, 0.0], (10, 1))

    def run(seed):
        rf = SimRangeFinder(targets, error_pct=5.0, seed=seed)
        return [rf.range() for _ in range(10)]

    assert run(3) == run(3)
    assert run(3) != run(9)


def test_exhausted_trajectory_returns_none():
    rf = SimRangeFinder([[0.0, 30.0, 0.0]], error_pct=0.0)
    rf.range()  # consume the one frame
    assert rf.range() is None
