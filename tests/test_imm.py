"""IMM coordinated-turn filter (change-order v2, C5).

The IMM bank {CV, CT(+w), CT(-w)} tracks a turning target with less lag than a
single CV filter, and still handles a straight line.
"""

import numpy as np
import pytest

from skyeye.core.kalman import IMMFilter, TargetKalman

DT = 1.0 / 30.0


def _circle(n, *, radius, turn_dps, centre=(160.0, 120.0), meas_std=3.0, seed=0):
    """Constant coordinated turn (circle) in the image plane + noisy measurements."""
    rng = np.random.default_rng(seed)
    w = np.radians(turn_dps)
    truth = np.array([[centre[0] + radius * np.cos(w * k * DT),
                       centre[1] + radius * np.sin(w * k * DT)] for k in range(n)])
    meas = truth + rng.normal(0.0, meas_std, truth.shape)
    return truth, meas


def test_initialises_from_first_measurement():
    imm = IMMFilter(DT)
    assert not imm.initialised
    imm.step(np.array([100.0, 50.0]))
    assert imm.initialised
    assert imm.position == pytest.approx([100.0, 50.0])


def test_imm_beats_cv_on_a_turn():
    truth, meas = _circle(240, radius=60.0, turn_dps=60.0, meas_std=3.0, seed=1)
    imm = IMMFilter(DT, turn_rate_dps=60.0, process_std=2.0, ct_process_std=8.0, meas_std=3.0)
    cv = TargetKalman(2, DT, model="cv", process_std=8.0, meas_std=3.0)
    imm_est = np.array([imm.step(z) for z in meas])
    cv_est = np.array([cv.step(z) for z in meas])
    warm = 60
    imm_err = np.linalg.norm(imm_est[warm:] - truth[warm:], axis=1).mean()
    cv_err = np.linalg.norm(cv_est[warm:] - truth[warm:], axis=1).mean()
    assert imm_err < cv_err


def test_imm_tracks_straight_line():
    # straight constant-velocity motion: IMM should still track tightly
    rng = np.random.default_rng(2)
    v = np.array([20.0, 5.0])
    truth = np.array([[10.0, 10.0] + v * (k * DT) for k in range(150)])
    meas = truth + rng.normal(0.0, 2.0, truth.shape)
    imm = IMMFilter(DT, meas_std=2.0)
    est = np.array([imm.step(z) for z in meas])
    warm = 50
    err = np.linalg.norm(est[warm:] - truth[warm:], axis=1).mean()
    assert err < 2.0  # better than the 2 px measurement noise


def test_mode_probabilities_sum_to_one():
    _, meas = _circle(60, radius=50.0, turn_dps=45.0, seed=3)
    imm = IMMFilter(DT)
    for z in meas:
        imm.step(z)
    assert imm.mu.sum() == pytest.approx(1.0)
    assert np.all(imm.mu >= 0.0)
