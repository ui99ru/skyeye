"""Track-comparison harness (bench/compare)."""

from bench.compare import compare, load_simple_tracks, load_skyeye_tracks
from skyeye.core.telemetry import TelemetryWriter, TrackRecord


def _line_tracks(tid, n=20, x0=10.0, dx=4.0, y=100.0):
    return [(k, tid, x0 + dx * k, y) for k in range(n)]


def test_identical_tracks_full_agreement():
    a = _line_tracks(0)
    m = compare(a, list(a))
    assert m["matched"] == m["points_a"] == m["points_b"]
    assert m["match_frac_a"] == 1.0 and m["match_frac_b"] == 1.0
    assert m["mean_match_dist_px"] == 0.0
    assert m["count_corr"] == 1.0 if m["count_corr"] is not None else True


def test_small_offset_still_matches():
    a = _line_tracks(0)
    b = [(f, tid, cx + 5.0, cy + 3.0) for f, tid, cx, cy in a]  # ~5.8 px off
    m = compare(a, b, max_match_dist=30.0)
    assert m["match_frac_a"] == 1.0
    assert abs(m["mean_match_dist_px"] - (5.0**2 + 3.0**2) ** 0.5) < 1e-6


def test_disjoint_tracks_no_match():
    a = _line_tracks(0, y=50.0)
    b = _line_tracks(1, y=400.0)              # far apart vertically
    m = compare(a, b, max_match_dist=30.0)
    assert m["matched"] == 0
    assert m["match_frac_a"] == 0.0


def test_loads_skyeye_csv(tmp_path):
    path = tmp_path / "tracks.csv"
    with TelemetryWriter(path) as w:
        w.write(TrackRecord(frame_idx=0, track_id=2, cx=100.0, cy=50.0, n_tracks=1))
        w.write(TrackRecord(frame_idx=1, track_id=2, cx=104.0, cy=50.0, n_tracks=1))
        w.write(TrackRecord(frame_idx=2, n_tracks=0))   # no-detection row, skipped
    tracks = load_skyeye_tracks(path)
    assert tracks == [(0, 2, 100.0, 50.0), (1, 2, 104.0, 50.0)]


def test_loads_simple_tracks_csv(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("frame_idx,track_id,cx,cy\n0,5,10.0,20.0\n1,5,11.0,21.0\n",
                    encoding="utf-8")
    assert load_simple_tracks(path) == [(0, 5, 10.0, 20.0), (1, 5, 11.0, 21.0)]
