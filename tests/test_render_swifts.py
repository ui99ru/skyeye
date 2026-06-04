"""Swift flock renderer + our detector/tracker run over it (branch B)."""

from skyeye.core.detector import MOG2Detector
from skyeye.core.tracker import MultiObjectTracker
from skyeye.simulation.render_swifts import render_swift_clip
from skyeye.swifts.video_source import VideoFileSource


def test_renders_and_our_pipeline_detects_swifts(tmp_path):
    clip = render_swift_clip(tmp_path / "swifts.mp4", n_swifts=5, width=480, height=270,
                             seconds=3.0, seed=1)
    assert clip.exists() and clip.stat().st_size > 0

    det, trk = MOG2Detector(), MultiObjectTracker()
    max_tracks = n_frames = 0
    with VideoFileSource(clip) as s:
        for f in s.frames():
            tracks = trk.update(det.detect(f))
            max_tracks = max(max_tracks, len(tracks))
            n_frames += 1
    assert n_frames > 30
    # our real detector+tracker should pick up several of the moving swifts
    assert max_tracks >= 3
