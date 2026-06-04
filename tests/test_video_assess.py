"""Render a tiny sky clip and assess engagement over it (branch C, video path)."""

import csv
import json

from skyeye.core.telemetry import BASE_COLUMNS
from skyeye.firing.telemetry import FIRING_EXTRA_COLUMNS
from skyeye.firing.video_assess import assess_video
from skyeye.platform.telemetry import PLATFORM_EXTRA_COLUMNS
from skyeye.simulation.render_clip import render_drone_clip


def _clip(tmp_path):
    return render_drone_clip(tmp_path / "clip.mp4", pre_s=1.0, post_s=1.0, seed=0)


def test_render_clip_writes_video(tmp_path):
    meta = _clip(tmp_path)
    assert meta.path.exists() and meta.path.stat().st_size > 0
    assert meta.cam_tilt_deg > 0  # camera aimed up at the fly-by


def test_assess_detects_and_writes_outputs(tmp_path):
    meta = _clip(tmp_path)
    out = tmp_path / "assess"
    summary = assess_video(meta.path, out, wingspan_m=meta.wingspan_m,
                           hfov_deg=meta.hfov_deg, cam_tilt_deg=meta.cam_tilt_deg)

    # the drone is found on a meaningful share of frames
    assert summary.detected_frames > 10
    assert summary.min_range_m is not None
    # all artefacts written
    assert (out / "annotated.mp4").exists() and (out / "annotated.mp4").stat().st_size > 0
    assert (out / "assess.json").exists()
    assert (out / "assess_meta.json").exists()

    # telemetry header is the composed contract
    with (out / "assess.csv").open() as fh:
        header = next(csv.reader(fh))
    assert header == BASE_COLUMNS + PLATFORM_EXTRA_COLUMNS + FIRING_EXTRA_COLUMNS


def test_rangefinder_beats_size_based(tmp_path):
    # the central finding: a rangefinder lifts P(hit) above the size-only estimate
    meta = _clip(tmp_path)
    summary = assess_video(meta.path, tmp_path / "a2", wingspan_m=meta.wingspan_m,
                           hfov_deg=meta.hfov_deg, cam_tilt_deg=meta.cam_tilt_deg)
    assert summary.mean_p_hit_with_rangefinder >= summary.mean_p_hit


def test_stabilize_and_center_outputs(tmp_path):
    meta = _clip(tmp_path)
    out = tmp_path / "assess"
    summary = assess_video(meta.path, out, wingspan_m=meta.wingspan_m, hfov_deg=meta.hfov_deg,
                           cam_tilt_deg=meta.cam_tilt_deg, stabilize=True, center=True)
    assert summary.stabilized and summary.centered_view
    assert summary.detected_frames > 5            # still tracks after stabilization
    assert (out / "centered.mp4").exists() and (out / "centered.mp4").stat().st_size > 0


def test_summary_json_roundtrip(tmp_path):
    meta = _clip(tmp_path)
    out = tmp_path / "assess"
    assess_video(meta.path, out, wingspan_m=meta.wingspan_m, hfov_deg=meta.hfov_deg,
                 cam_tilt_deg=meta.cam_tilt_deg)
    data = json.loads((out / "assess.json").read_text())
    assert data["range_source"].startswith("size-based")
    assert 0.0 <= data["mean_p_hit"] <= 1.0
