"""Label-derived quality gate (branch C, P1)."""

from skyeye.datasets.quality import assess_clip
from skyeye.datasets.schema import LabelBox


def _track(n, x, y, w, h):
    return [LabelBox(i, x, y, w, h) for i in range(n)]


def test_good_clip_passes():
    boxes = _track(30, 400, 300, 40, 30)          # mid-size, well-resolved
    v = assess_clip(boxes, 1920, 1080)
    assert v.ok and v.reasons == ["ok"]
    assert v.stats["n_frames"] == 30


def test_no_labels_fails():
    v = assess_clip([], 1920, 1080)
    assert not v.ok and "no labels" in v.reasons[0]


def test_too_small_target_quarantined():
    boxes = _track(30, 10, 10, 6, 5)              # min-dim 5 px < 15
    v = assess_clip(boxes, 1920, 1080)
    assert not v.ok and any("too small" in r for r in v.reasons)


def test_frame_filling_quarantined():
    boxes = _track(30, 0, 0, 1600, 900)           # ~69% of frame -> range floors
    v = assess_clip(boxes, 1920, 1080)
    assert not v.ok and any("frame-filling" in r for r in v.reasons)


def test_too_few_frames_quarantined():
    boxes = _track(5, 400, 300, 40, 30)
    v = assess_clip(boxes, 1920, 1080)
    assert not v.ok and any("too few" in r for r in v.reasons)


def test_unknown_frame_size_skips_fill_check():
    boxes = _track(30, 0, 0, 5000, 5000)          # huge, but size unknown
    v = assess_clip(boxes, 0, 0)
    assert v.stats["max_frame_frac"] is None
    assert not any("frame-filling" in r for r in v.reasons)
