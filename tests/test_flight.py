"""Swift flight metrics from tracks (change-order v2, analysis)."""

import numpy as np

from skyeye.analysis.flight import flock_series, per_track_flight, summary

FPS = 30.0


def _straight_track(tid, speed_px_per_frame=4.0, n=30, y=100.0):
    """One track moving right at constant speed."""
    return [{"t_ms": k * 1000.0 / FPS, "track_id": tid,
             "cx": 10.0 + speed_px_per_frame * k, "cy": y,
             "vx": speed_px_per_frame, "vy": 0.0, "n_tracks": 1} for k in range(n)]


def test_straight_track_speed_and_no_turn():
    rows = _straight_track(0, speed_px_per_frame=4.0, n=30)
    tf = per_track_flight(rows, FPS)[0]
    assert abs(tf.mean_speed_px_s - 4.0 * FPS) < 1e-6     # 4 px/frame -> 120 px/s
    assert tf.mean_abs_turn_rate_dps < 1e-6               # straight -> no turning
    assert abs(tf.path_length_px - 4.0 * 29) < 1e-6       # 29 steps


def test_circular_track_turn_rate():
    # constant turn: position on a circle at angular rate w
    n, w, r = 60, np.radians(90.0), 50.0   # 90 deg/s
    rows = []
    for k in range(n):
        th = w * k / FPS
        rows.append({"t_ms": k * 1000.0 / FPS, "track_id": 7,
                     "cx": 100 + r * np.cos(th), "cy": 100 + r * np.sin(th),
                     "vx": 0.0, "vy": 0.0, "n_tracks": 1})
    tf = per_track_flight(rows, FPS)[0]
    assert abs(tf.mean_abs_turn_rate_dps - 90.0) < 5.0    # ~90 deg/s


def test_short_tracks_dropped():
    rows = _straight_track(0, n=3)            # below min_frames=5
    assert per_track_flight(rows, FPS, min_frames=5) == []


def test_flock_series_counts_and_spread():
    # two tracks present each frame, separated vertically
    rows = []
    for k in range(10):
        t = k * 1000.0 / FPS
        rows.append({"t_ms": t, "track_id": 0, "cx": 10.0 + 4 * k, "cy": 50.0,
                     "vx": 4.0, "vy": 0.0, "n_tracks": 2})
        rows.append({"t_ms": t, "track_id": 1, "cx": 10.0 + 4 * k, "cy": 150.0,
                     "vx": 4.0, "vy": 0.0, "n_tracks": 2})
    fs = flock_series(rows, FPS)
    assert fs.n_tracks.max() == 2
    assert np.allclose(fs.mean_speed_px_s, 4.0 * FPS)
    assert np.all(fs.spread_px > 0)            # two separated tracks -> nonzero spread


def test_summary_keys():
    rows = _straight_track(0, n=30) + _straight_track(1, n=30, y=200.0)
    s = summary(rows, FPS)
    assert s["n_tracks_total"] == 2
    assert s["mean_speed_px_s"] > 0
    assert s["peak_concurrent_tracks"] >= 1
