"""Per-clip manifest loader (branch C samples)."""

import json

from skyeye.firing.samples import (
    DEFAULT_CAM_TILT_DEG,
    DEFAULT_WINGSPAN_M,
    ClipManifest,
    load_manifest,
    manifest_path,
)


def test_missing_manifest_returns_none(tmp_path):
    assert load_manifest(tmp_path / "clip.mp4") is None


def test_loads_full_manifest(tmp_path):
    video = tmp_path / "flyby.mp4"
    manifest_path(video).write_text(json.dumps({
        "wingspan_m": 1.2, "hfov_deg": 60, "cam_tilt_deg": 8,
        "license": "CC-BY-4.0", "source": "http://x", "notes": "n",
    }))
    m = load_manifest(video)
    assert isinstance(m, ClipManifest)
    assert m.wingspan_m == 1.2 and m.hfov_deg == 60 and m.cam_tilt_deg == 8
    assert m.license == "CC-BY-4.0" and m.source == "http://x"


def test_partial_manifest_fills_defaults(tmp_path):
    video = tmp_path / "clip.mp4"
    manifest_path(video).write_text(json.dumps({"hfov_deg": 90}))
    m = load_manifest(video)
    assert m.hfov_deg == 90
    assert m.wingspan_m == DEFAULT_WINGSPAN_M
    assert m.cam_tilt_deg == DEFAULT_CAM_TILT_DEG
