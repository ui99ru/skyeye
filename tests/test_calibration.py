"""Weapon calibration: fitting offset + dispersion and interpolating them (§8)."""

from math import sqrt

import numpy as np
import pytest

from skyeye.firing.calibration import CalibrationModel, fit_calibration, linear_model


def test_fit_recovers_offset_and_sigma():
    rng = np.random.default_rng(0)
    true_offset = np.array([0.2, 0.1])     # |offset| = sqrt(0.05) ~ 0.2236
    comp_sigma = 0.15
    shots = {}
    for d in (20.0, 30.0):
        shots[d] = true_offset + rng.normal(0.0, comp_sigma, size=(5000, 2))
    model = fit_calibration(shots)
    for d in (20.0, 30.0):
        assert model.offset_at(d) == pytest.approx(float(np.linalg.norm(true_offset)), abs=0.02)
        # two independent components -> radial RMS spread = sqrt(2) * comp_sigma
        assert model.sigma_at(d) == pytest.approx(sqrt(2.0) * comp_sigma, rel=0.05)


def test_linear_model_interpolates_and_extrapolates():
    m = linear_model(offset_m_at_30m=0.3, sigma_m_at_30m=0.3)
    assert m.sigma_at(15.0) == pytest.approx(0.15, abs=1e-9)
    assert m.sigma_at(30.0) == pytest.approx(0.30, abs=1e-9)
    assert m.sigma_at(60.0) == pytest.approx(0.60, abs=1e-9)   # extrapolates past the anchor
    assert m.offset_at(45.0) == pytest.approx(0.45, abs=1e-9)


def test_validation():
    with pytest.raises(ValueError):
        CalibrationModel(distances_m=(30.0, 20.0), offset_m=(0.1, 0.2), sigma_m=(0.3, 0.3))
    with pytest.raises(ValueError):
        CalibrationModel(distances_m=(20.0,), offset_m=(0.1, 0.2), sigma_m=(0.3,))
    with pytest.raises(ValueError):
        fit_calibration({})
