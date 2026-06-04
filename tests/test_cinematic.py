"""Intercept cinematic render (branch C)."""

from skyeye.firing.cinematic import render_intercept


def test_renders_video_and_downs_with_rangefinder(tmp_path):
    out = tmp_path / "intercept.mp4"
    r = render_intercept(out_path=out, seed=4, with_rangefinder=True)
    assert out.exists() and out.stat().st_size > 0
    assert r.frames > 0 and r.shots > 0
    assert r.hit and r.hit_shot is not None and r.range_at_hit_m is not None


def test_each_ball_uses_real_per_shot_chance(tmp_path):
    # every logged shot carries its modelled P(hit) in [0, 1] at its range
    r = render_intercept(out_path=tmp_path / "a.mp4", seed=4, with_rangefinder=True)
    assert r.shot_log
    assert all(0.0 <= s["p_hit"] <= 1.0 for s in r.shot_log)


def test_rangefinder_off_is_much_harder(tmp_path):
    # the central finding: without a rangefinder the same burst is far weaker
    on = render_intercept(out_path=tmp_path / "on.mp4", seed=4, with_rangefinder=True)
    off = render_intercept(out_path=tmp_path / "off.mp4", seed=4, with_rangefinder=False)
    p_on = max(s["p_hit"] for s in on.shot_log)
    p_off = max(s["p_hit"] for s in off.shot_log)
    assert p_on > p_off
