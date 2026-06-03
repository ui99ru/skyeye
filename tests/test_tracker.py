"""Multi-object tracker — Hungarian association (change-order v2, C4).

Stable ids on a single object, confirmation/birth, death after max_age, two
parallel tracks, and no spurious tracks while objects stay separated.
"""

import numpy as np

from skyeye.core.datatypes import Detection
from skyeye.core.interfaces import Tracker
from skyeye.core.tracker import MultiObjectTracker


def _det(cx, cy, s=20.0, conf=1.0):
    return Detection(bbox=(cx - s / 2, cy - s / 2, s, s), confidence=conf, class_name=None)


def test_implements_protocol():
    assert isinstance(MultiObjectTracker(), Tracker)


def test_single_object_stable_id():
    trk = MultiObjectTracker(min_hits=3, max_distance=40)
    seen = [[t.id for t in trk.update([_det(20 + 5 * k, 120)])] for k in range(15)]
    assert seen[0] == [] and seen[1] == []          # not yet confirmed
    confirmed_ids = {i for fr in seen[2:] for i in fr}
    assert confirmed_ids == {0}                      # one stable id
    assert all(len(fr) == 1 for fr in seen[2:])


def test_confirmation_after_min_hits():
    trk = MultiObjectTracker(min_hits=3, max_distance=40)
    out = [len(trk.update([_det(100, 100)])) for _ in range(4)]
    assert out == [0, 0, 1, 1]                       # confirmed on the 3rd hit


def test_track_dies_after_max_age():
    trk = MultiObjectTracker(min_hits=2, max_age=5, max_distance=40)
    for k in range(6):
        trk.update([_det(50 + 2 * k, 100)])
    assert len(trk.tracks) == 1
    for _ in range(6):                               # >max_age frames with nothing
        trk.update([])
    assert trk.tracks == []


def test_two_parallel_tracks_stable():
    trk = MultiObjectTracker(min_hits=2, max_distance=40)
    seen = []
    for k in range(12):
        out = trk.update([_det(20 + 4 * k, 80), _det(20 + 4 * k, 200)])
        seen.append(sorted(t.id for t in out))
    assert len(seen[-1]) == 2
    ids = {i for fr in seen[3:] for i in fr}
    assert ids == {0, 1}


def test_no_spurious_tracks_when_separated():
    trk = MultiObjectTracker(min_hits=2, max_distance=60)
    for k in range(10):
        trk.update([_det(20 + 10 * k, 100), _det(300 - 10 * k, 180)])
    assert trk._next_id == 2                          # only two tracks ever created


def test_coasts_through_gap_and_keeps_id():
    trk = MultiObjectTracker(min_hits=3, max_age=10, max_distance=40)
    for k in range(5):                                # confirm a track @10 px/frame
        trk.update([_det(20 + 10 * k, 100)])
    for _ in range(3):                                # 3-frame gap -> coast
        assert trk.update([]) == []                   # nothing seen during the gap
    assert len(trk.tracks) == 1                        # survived (max_age 10 > 3)
    assert trk.tracks[0].cx > 60.0                     # coasted past last seen x=60
    out = trk.update([_det(20 + 10 * 8, 100)])         # detection resumes ahead
    assert len(out) == 1 and out[0].id == 0            # same track, reacquired
    assert trk._next_id == 1                           # no respawn


def test_smoothing_reduces_jitter():
    rng = np.random.default_rng(0)
    trk = MultiObjectTracker(min_hits=3, max_distance=50, meas_std=2.0, process_std=10.0)
    true, est = [], []
    for k in range(60):
        tx, ty = 20.0 + 4.0 * k, 100.0
        out = trk.update([_det(tx + rng.normal(0, 2), ty + rng.normal(0, 2))])
        if out:
            true.append((tx, ty))
            est.append((out[0].cx, out[0].cy))
    err = np.linalg.norm(np.array(est) - np.array(true), axis=1)
    assert err[10:].mean() < 2.0                       # smoothed below the 2 px noise
