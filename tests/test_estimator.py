"""Lead-aiming estimator (iteration S4c).

End-to-end through sensor + rangefinder on the real flight profiles: the
world-frame estimate tracks truth, and the lead point lands on the *future*
truth (t + latency) far better than aiming at the current estimate would.
"""

import numpy as np
import pytest

from tracker.geometry import CameraModel, world_to_angles
from tracker.prediction.estimator import TargetEstimator
from tracker.simulation.drone_sim import PROFILES, straight_pass
from tracker.simulation.range_finder_sim import SimRangeFinder
from tracker.simulation.sensor_sim import SimSensor

FPS = 60.0
DT = 1.0 / FPS
LATENCY_S = 0.12
CAM = CameraModel.from_fov(1920, 1080, hfov_deg=66.0)


def _run_perfect_tracking(profile, *, noise=False):
    """Camera points exactly at the moving target; collect estimator output.

    Returns (truth_positions, lead_points, current_points) aligned per frame.
    """
    sim = straight_pass(profile, closest_m=30.0, bearing_deg=0.0, dt=DT)
    pos = sim.as_arrays()["position"]

    shared = {"angle": (0.0, 0.0)}
    ang = lambda: shared["angle"]  # noqa: E731

    sensor = SimSensor(
        CAM, FPS, pos, angle_provider=ang, wingspan_m=profile.wingspan_m,
        centroid_sigma_px=(2.0 if noise else 0.0),
        size_noise_pct=(10.0 if noise else 0.0),
        dropout_prob=0.0, latency_frames=0, seed=1,
    )
    ranger = SimRangeFinder(pos, angle_provider=ang, error_pct=(3.0 if noise else 0.0),
                            beam_deg=180.0, max_range_m=200.0, seed=2)
    est = TargetEstimator(CAM, DT, latency_s=LATENCY_S, model="cv",
                          process_std=2.0, meas_std=0.3)

    lead, current = [], []
    for k in range(len(pos)):
        pan, tilt, _ = world_to_angles(pos[k])
        shared["angle"] = (pan, tilt)
        frame = sensor.read()
        dets = sensor.detect(frame)
        rng = ranger.range()
        est.update(dets[0] if dets else None, rng, pan, tilt)
        lead.append(est.lead_point() if est.ready else np.full(3, np.nan))
        current.append(est.current_point if est.ready else np.full(3, np.nan))
    return pos, np.array(lead), np.array(current)


@pytest.mark.parametrize("profile", list(PROFILES.values()))
def test_lead_matches_future_truth(profile):
    pos, lead, _ = _run_perfect_tracking(profile)
    lag = round(LATENCY_S * FPS)
    warm = 120
    # lead[k] predicts where the target will be at k + lag
    errors = np.linalg.norm(lead[warm:-lag] - pos[warm + lag :], axis=1)
    assert errors.mean() < 0.5  # metres, straight (constant-velocity) pass


@pytest.mark.parametrize("profile", list(PROFILES.values()))
def test_lead_beats_no_lead(profile):
    pos, lead, current = _run_perfect_tracking(profile)
    lag = round(LATENCY_S * FPS)
    warm = 120
    future = pos[warm + lag :]
    lead_err = np.linalg.norm(lead[warm:-lag] - future, axis=1).mean()
    naive_err = np.linalg.norm(current[warm:-lag] - future, axis=1).mean()
    # aiming at the current estimate misses the future point by ~v*latency;
    # the lead point closes most of that gap
    assert lead_err < 0.5 * naive_err


def test_ready_only_after_first_measurement():
    est = TargetEstimator(CAM, DT, latency_s=LATENCY_S)
    assert not est.ready
    # a coast call before any measurement must not crash or initialise
    est.update(None, None, 0.0, 0.0)
    assert not est.ready


def test_tracks_under_noise():
    pos, lead, current = _run_perfect_tracking(PROFILES["cruise_wing"], noise=True)
    warm = 150
    err = np.linalg.norm(current[warm:] - pos[warm:], axis=1)
    assert err.mean() < 1.0  # metres, with sensor + range noise on
