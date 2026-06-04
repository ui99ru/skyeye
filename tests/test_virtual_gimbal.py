"""Virtual gimbal — image-plane target-lock (digital pan-tilt-zoom)."""

import numpy as np

from skyeye.swifts.virtual_gimbal import VirtualGimbal


def test_smoothed_center_converges_to_target():
    g = VirtualGimbal(640, 480, gain=0.3)
    target = (500.0, 120.0)
    for _ in range(60):
        g.view(np.zeros((480, 640, 3), np.uint8), target)
    sx, sy = g.smoothed_center
    assert abs(sx - target[0]) < 1.0 and abs(sy - target[1]) < 1.0


def test_target_lands_near_centre():
    g = VirtualGimbal(640, 480, gain=1.0, zoom=1.0)  # gain 1 -> instant lock
    img = np.zeros((480, 640, 3), np.uint8)
    img[118:122, 498:502] = 255  # a bright marker at the target
    out = g.view(img, (500.0, 120.0))
    ys, xs = np.where(out[..., 0] > 128)
    assert abs(xs.mean() - 320) < 6 and abs(ys.mean() - 240) < 6


def test_coasts_when_target_missing():
    g = VirtualGimbal(640, 480, gain=0.5)
    g.view(np.zeros((480, 640, 3), np.uint8), (500.0, 120.0))
    before = g.smoothed_center
    g.view(np.zeros((480, 640, 3), np.uint8), None)  # no target -> hold
    assert g.smoothed_center == before


def test_view_preserves_shape():
    g = VirtualGimbal(320, 240, zoom=1.5)
    out = g.view(np.zeros((240, 320, 3), np.uint8), (100.0, 100.0))
    assert out.shape == (240, 320, 3)
