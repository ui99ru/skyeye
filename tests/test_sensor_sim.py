"""Sensor model invariants (iteration S2 DoD).

Pixel size matches the brief's feasibility math, FOV culling works, and the
noise/latency/dropout models behave. Determinism via seed.
"""

import numpy as np
import pytest

from skyeye.core.geometry import CameraModel
from skyeye.core.interfaces import Detector, Sensor
from skyeye.simulation.sensor_sim import SimSensor

# 90 deg / 1920 px -> fx = 960, so px/m at distance D = 960 / D (brief 3.1).
CAM90 = CameraModel.from_fov(1920, 1080, hfov_deg=90.0)


def _clean_sensor(target_positions, **kw):
    """Sensor with all noise off — deterministic geometric projection."""
    defaults = dict(
        wingspan_m=1.0, centroid_sigma_px=0.0, size_noise_pct=0.0,
        dropout_prob=0.0, latency_frames=0,
    )
    defaults.update(kw)
    return SimSensor(CAM90, fps=60.0, target_positions=np.asarray(target_positions), **defaults)


def test_implements_protocols():
    s = _clean_sensor([[0.0, 30.0, 0.0]])
    assert isinstance(s, Sensor)
    assert isinstance(s, Detector)


def test_pixel_size_matches_brief():
    # target on-axis (due north) at 30 m, 1 m wingspan -> 960/30 = 32 px wide
    s = _clean_sensor([[0.0, 30.0, 0.0]])
    frame = s.read()
    dets = s.detect(frame)
    assert len(dets) == 1
    det = dets[0]
    _, _, w, _ = det.bbox
    assert w == pytest.approx(32.0, rel=1e-6)        # 960 / 30
    assert det.centroid == pytest.approx((960.0, 540.0), abs=1e-6)


def test_pixel_size_scales_inverse_with_distance():
    for d in (20.0, 30.0, 40.0):
        s = _clean_sensor([[0.0, d, 0.0]])
        w = s.detect(s.read())[0].bbox[2]
        assert w == pytest.approx(960.0 / d, rel=1e-6)


def test_behind_camera_no_detection():
    s = _clean_sensor([[0.0, -30.0, 0.0]])  # due south; camera faces north
    assert s.detect(s.read()) == []


def test_outside_frame_no_detection():
    s = _clean_sensor([[200.0, 30.0, 0.0]])  # far east, off the right edge
    assert s.detect(s.read()) == []


def test_dropout_extremes():
    always = _clean_sensor([[0.0, 30.0, 0.0]], dropout_prob=1.0)
    assert always.detect(always.read()) == []
    never = _clean_sensor([[0.0, 30.0, 0.0]], dropout_prob=0.0)
    assert len(never.detect(never.read())) == 1


def test_latency_delays_detection_by_n_frames():
    # px = 960 + 960 * E / 30 = 960 + 32 * k  (E_k = k)
    targets = [[float(k), 30.0, 0.0] for k in range(6)]
    latency = 2
    s = _clean_sensor(targets, latency_frames=latency)
    seen = []
    for _ in range(6):
        frame = s.read()
        seen.append(s.detect(frame))
    # first `latency` detects are empty (not warmed up)
    assert seen[0] == [] and seen[1] == []
    # from frame `latency` on, detection reflects target `latency` frames back
    for i in range(latency, 6):
        px = seen[i][0].centroid[0]
        assert px == pytest.approx(960.0 + 32.0 * (i - latency), rel=1e-6)


def test_seed_reproducibility():
    targets = [[float(k) * 0.2, 30.0, 0.0] for k in range(10)]

    def run(seed):
        s = SimSensor(CAM90, 60.0, np.asarray(targets), wingspan_m=1.0,
                      centroid_sigma_px=4.0, size_noise_pct=10.0, dropout_prob=0.05,
                      seed=seed)
        out = []
        for _ in range(10):
            d = s.detect(s.read())
            out.append(d[0].bbox if d else None)
        return out

    assert run(1) == run(1)
    assert run(1) != run(2)
