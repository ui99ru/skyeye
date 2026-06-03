"""Kalman filter behaviour (iteration S4b).

Filtering reduces measurement variance, the velocity/acceleration estimates
converge to truth, covariance grows on predict and shrinks on update, and the
CA model tracks a manoeuvring target with less lag than CV.
"""

import numpy as np
import pytest

from tracker.prediction.kalman import TargetKalman

DT = 1.0 / 60.0


def _cv_track(v, n, meas_std, seed, p0=None):
    """Noisy measurements of a constant-velocity truth track."""
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    p0 = np.zeros_like(v) if p0 is None else np.asarray(p0, float)
    truth = np.array([p0 + v * (k * DT) for k in range(n)])
    meas = truth + rng.normal(0.0, meas_std, truth.shape)
    return truth, meas


def test_invalid_model_raises():
    with pytest.raises(ValueError):
        TargetKalman(3, DT, model="quadratic")


def test_cv_reduces_measurement_variance():
    truth, meas = _cv_track([5.0, 0.0, 0.0], 600, meas_std=0.5, seed=1)
    kf = TargetKalman(3, DT, model="cv", process_std=1.0, meas_std=0.5)
    est = np.array([kf.step(z) for z in meas])
    warm = 120  # skip convergence transient
    err_filt = np.linalg.norm(est[warm:] - truth[warm:], axis=1)
    err_meas = np.linalg.norm(meas[warm:] - truth[warm:], axis=1)
    assert err_filt.mean() < err_meas.mean()  # filtering helps


def test_cv_velocity_converges():
    truth, meas = _cv_track([5.0, -2.0, 0.0], 600, meas_std=0.5, seed=2)
    kf = TargetKalman(3, DT, model="cv", process_std=1.0, meas_std=0.5)
    for z in meas:
        kf.step(z)
    assert kf.velocity == pytest.approx([5.0, -2.0, 0.0], abs=0.5)


def test_image_frame_2d():
    truth, meas = _cv_track([30.0, 10.0], 900, meas_std=2.0, seed=3, p0=[960.0, 540.0])
    kf = TargetKalman(2, DT, model="cv", process_std=10.0, meas_std=2.0)
    vels, est = [], []
    for z in meas:
        est.append(kf.step(z))
        vels.append(kf.velocity)
    tail_vel = np.array(vels[-200:]).mean(axis=0)  # steady-state estimate
    assert tail_vel == pytest.approx([30.0, 10.0], abs=2.0)
    assert np.array(est).shape[1] == 2


def test_predict_grows_update_shrinks_covariance():
    kf = TargetKalman(3, DT, model="cv", process_std=1.0, meas_std=0.5)
    kf.step(np.array([0.0, 30.0, 0.0]))  # initialise
    t0 = np.trace(kf.P)
    kf.predict()
    t1 = np.trace(kf.P)
    kf.update(np.array([0.0, 30.0, 0.0]))
    t2 = np.trace(kf.P)
    assert t1 > t0   # prediction adds uncertainty
    assert t2 < t1   # measurement removes it


def test_predict_position_extrapolates_constant_velocity():
    # noiseless exact measurements -> estimate should match truth, and the
    # forward extrapolation should land on the future truth point
    v = np.array([5.0, 1.0, 0.0])
    truth, meas = _cv_track(v, 300, meas_std=0.0, seed=0)
    kf = TargetKalman(3, DT, model="cv", process_std=0.5, meas_std=0.05)
    for z in meas:
        kf.step(z)
    ahead = 0.12  # ~chain latency
    predicted = kf.predict_position(ahead)
    expected = truth[-1] + v * ahead
    assert predicted == pytest.approx(expected, abs=0.1)


def test_ca_tracks_acceleration_better_than_cv():
    # constant-acceleration truth
    a = np.array([3.0, 0.0, 0.0])
    rng = np.random.default_rng(7)
    n, meas_std = 600, 0.2
    truth = np.array([0.5 * a * (k * DT) ** 2 for k in range(n)])
    meas = truth + rng.normal(0.0, meas_std, truth.shape)

    cv = TargetKalman(3, DT, model="cv", process_std=2.0, meas_std=meas_std)
    ca = TargetKalman(3, DT, model="ca", process_std=1.0, meas_std=meas_std)
    cv_est, ca_est, accs = [], [], []
    for z in meas:
        cv_est.append(cv.step(z))
        ca_est.append(ca.step(z))
        accs.append(ca.acceleration)
    cv_est, ca_est = np.array(cv_est), np.array(ca_est)

    warm = 150
    cv_err = np.linalg.norm(cv_est[warm:] - truth[warm:], axis=1).mean()
    ca_err = np.linalg.norm(ca_est[warm:] - truth[warm:], axis=1).mean()
    tail_acc = np.array(accs[-150:]).mean(axis=0)  # steady-state estimate
    assert ca_err < cv_err                          # CA lags less on a manoeuvre
    assert tail_acc == pytest.approx(a, abs=0.5)
