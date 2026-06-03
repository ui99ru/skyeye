"""Ballistics: the time-of-flight anchor, drop, and the intercept solve (§2.2)."""

import numpy as np
import pytest

from skyeye.core.kalman import TargetKalman
from skyeye.firing.ballistics import (
    BallisticsParams,
    aim_correction,
    gravity_drop_m,
    solve_intercept,
    time_of_flight,
)


def _bp():
    return BallisticsParams()


def _moving_kf(v=None, p0=None, dt=1.0 / 60.0):
    """A warmed CV world-frame filter moving at constant velocity ``v``."""
    v = np.array([20.0, 0.0, 0.0]) if v is None else v
    p0 = np.array([0.0, 40.0, 12.0]) if p0 is None else p0
    kf = TargetKalman(3, dt, model="cv", meas_std=0.01, process_std=0.1)
    p = p0.copy()
    for _ in range(40):
        kf.step(p)
        p = p + v * dt
    return kf


def test_tof_matches_brief_table():
    bp = _bp()
    for range_m, expected_s in [(20, 0.23), (30, 0.35), (40, 0.47)]:
        assert time_of_flight(range_m, bp) == pytest.approx(expected_s, abs=0.02)


def test_tof_zero_velocity_raises():
    with pytest.raises(ValueError):
        time_of_flight(30.0, BallisticsParams(muzzle_velocity_mps=0.0))


def test_gravity_drop_grows_and_value():
    bp = _bp()
    assert gravity_drop_m(0.46, bp) > gravity_drop_m(0.23, bp)
    assert gravity_drop_m(0.46, bp) == pytest.approx(0.5 * 9.81 * 0.46**2, abs=1e-6)


def test_aim_correction_raises_tilt_not_pan():
    d_pan, d_tilt = aim_correction(np.array([0.0, 30.0, 12.0]), _bp())
    assert d_pan == 0.0
    assert d_tilt > 0.0  # barrel raised to compensate the drop


def test_solve_intercept_converges_and_leads():
    bp = _bp()
    kf = _moving_kf()
    sol = solve_intercept(kf, now_s=1.0, bp=bp, calib=None, latency_s=0.12)
    assert sol.converged
    assert sol.tof_s > 0.0
    # the intercept is downrange of the current estimate, along the velocity
    lead = sol.intercept_point_world - kf.position
    assert float(lead @ kf.velocity) > 0.0


def test_solve_intercept_fire_time_offset():
    bp = _bp()
    sol = solve_intercept(_moving_kf(), now_s=2.0, bp=bp, calib=None, latency_s=0.12)
    # the command is issued latency + trigger_delay ahead of now
    assert sol.fire_time_s == pytest.approx(2.0 + 0.12 + bp.trigger_delay_s, abs=1e-9)
