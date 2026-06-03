"""Pursuit dynamics (brief 12.1)."""

import pytest

from skyeye.analysis.pursuit_dynamics import simulate_pursuit


def test_invalid_law_raises():
    with pytest.raises(ValueError):
        simulate_pursuit((0, 0), 2.0, (10, 0), (0, 1), law="zigzag")


def test_pure_pursuit_catches_slower_target():
    r = simulate_pursuit((0, 0), 2.0, (10, 0), (0, 1.0), law="pure", capture_radius=0.3)
    assert r.captured
    assert r.time_s < 30.0
    assert r.miss_distance == 0.0


def test_pn_beats_pure_on_crossing_target():
    # crossing target: PN leads, pure tail-chases -> PN intercepts sooner
    kw = dict(pursuer_speed=2.0, target_pos=(10, 0), target_vel=(0, 1.0), capture_radius=0.3)
    pure = simulate_pursuit((0, 0), law="pure", **kw)
    pn = simulate_pursuit((0, 0), law="pn", nav_constant=3.0, **kw)
    assert pure.captured and pn.captured
    assert pn.time_s < pure.time_s          # lead guidance is more efficient


def test_slower_pursuer_cannot_catch_fleeing_target():
    # pursuer slower than a target running straight away -> never captured
    r = simulate_pursuit((0, 0), 0.5, (5, 0), (1.0, 0.0), law="pure",
                         capture_radius=0.3, max_time=20.0)
    assert not r.captured
    assert r.miss_distance > 0.3


def test_paths_recorded():
    r = simulate_pursuit((0, 0), 2.0, (10, 0), (0, 1.0), law="pn")
    assert r.pursuer_path.shape[1] == 2
    assert len(r.pursuer_path) == len(r.target_path)
