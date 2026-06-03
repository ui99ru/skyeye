"""Sim trigger + shot-impact world model (branch C)."""

import numpy as np
import pytest

from skyeye.core.geometry import camera_basis, world_to_angles
from skyeye.core.interfaces import Trigger
from skyeye.firing.ballistics import BallisticsParams
from skyeye.firing.calibration import linear_model
from skyeye.simulation.trigger_sim import SimTrigger, is_hit, sample_impact


def test_satisfies_protocol():
    assert isinstance(SimTrigger(), Trigger)


def test_arm_gates_fire():
    t = SimTrigger()
    t.fire(10.0)
    assert t.state().shots == 0          # disarmed: no-op
    t.arm(True)
    t.fire(20.0)
    st = t.state()
    assert st.armed and st.shots == 1 and st.last_fire_t_ms == 20.0


def test_sample_impact_zero_sigma_is_exact():
    calib = linear_model(offset_m_at_30m=0.0, sigma_m_at_30m=0.0)
    point = np.array([0.0, 30.0, 12.0])
    out = sample_impact(point, 30.0, calib, BallisticsParams(), np.random.default_rng(0))
    assert np.allclose(out, point)


def test_sample_impact_spread_matches_sigma():
    calib = linear_model(offset_m_at_30m=0.0, sigma_m_at_30m=0.3)
    point = np.array([0.0, 30.0, 12.0])
    rng = np.random.default_rng(1)
    samples = np.array([sample_impact(point, 30.0, calib, BallisticsParams(), rng)
                        for _ in range(5000)])
    assert np.allclose(samples.mean(axis=0), point, atol=0.03)
    pan, tilt, _ = world_to_angles(point)
    right, _, _ = camera_basis(pan, tilt)
    proj = (samples - point) @ right
    assert float(np.mean(proj)) == pytest.approx(0.0, abs=0.05)  # zero mean across bore
    assert float(np.std(proj)) == pytest.approx(0.3, rel=0.1)


def test_is_hit_geometry():
    target = np.array([0.0, 30.0, 12.0])
    assert is_hit(target + np.array([0.1, 0.0, 0.0]), target, 0.425)
    assert not is_hit(target + np.array([1.0, 0.0, 0.0]), target, 0.425)
