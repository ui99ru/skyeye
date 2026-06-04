"""Camera ego-motion stabilization (frame normalization)."""

import cv2
import numpy as np

from skyeye.core.detector import MOG2Detector
from skyeye.simulation.render_clip import render_drone_clip
from skyeye.swifts.stabilize import StabilizedSource, estimate_affine
from skyeye.swifts.video_source import FramesSource


def test_estimate_affine_recovers_translation():
    rng = np.random.default_rng(0)
    prev = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    dx, dy = 7.0, -4.0
    cur = cv2.warpAffine(prev, np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]]), (320, 240),
                         borderMode=cv2.BORDER_REFLECT)
    m = estimate_affine(prev, cur)
    assert m is not None
    assert m[0, 2] == np.float32(dx) or abs(m[0, 2] - dx) < 1.0
    assert abs(m[1, 2] - dy) < 1.0


def _shaky_frames(tmp_path):
    """Rendered clip frames with a synthetic sinusoidal camera shake added."""
    meta = render_drone_clip(tmp_path / "clip.mp4", pre_s=1.0, post_s=1.0, seed=0)
    cap = cv2.VideoCapture(str(meta.path))
    frames = []
    k = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        dx, dy = 18 * np.sin(k / 4.0), 12 * np.cos(k / 5.0)  # jitter, px
        shaken = cv2.warpAffine(img, np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]]),
                                (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
        frames.append(shaken)
        k += 1
    cap.release()
    return frames


def _residual_motion(frames):
    """Mean inter-frame background translation magnitude across a frame list (px)."""
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    mags = []
    for a, b in zip(grays, grays[1:], strict=False):
        m = estimate_affine(a, b)
        if m is not None:
            mags.append(float(np.hypot(m[0, 2], m[1, 2])))
    return float(np.mean(mags)) if mags else 0.0


def _drone_found_frames(source):
    det = MOG2Detector()
    return sum(int(len(det.detect(f)) > 0) for f in source.frames())


def test_stabilization_removes_background_motion(tmp_path):
    shaky = _shaky_frames(tmp_path)
    stabilized = [f.image for f in StabilizedSource(FramesSource(shaky)).frames()]
    shaky_motion = _residual_motion(shaky)
    stab_motion = _residual_motion(stabilized)
    # after stabilization the residual background motion is a fraction of the shake
    assert shaky_motion > 1.0
    assert stab_motion < 1.0
    assert stab_motion < 0.5 * shaky_motion
    # the drone is still detectable on the stabilized stream
    assert _drone_found_frames(FramesSource(stabilized)) > 5
