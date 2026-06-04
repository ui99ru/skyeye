"""Virtual gimbal — keep the detected target centred in the output view.

The image-plane analogue of branch A's PBVS/IBVS guidance: instead of moving a real
pan-tilt mount, it digitally pans/tilts/zooms the *frame* so the tracked target
stays in the centre. Same control idea as ``skyeye.platform.gimbal.IBVSGuidance``
(drive the centroid-to-centre pixel error to zero), reduced to a first-order servo
on the crop centre, with optional zoom to enlarge a small far target.

This is a **post-detection** rendering for a clean, target-locked view. It must not
feed the detector: centring the target makes the background move, which breaks
background subtraction (detect on the stabilized view, present the centred view).
When the target is missing it coasts on the last smoothed position.
"""

from __future__ import annotations

import cv2
import numpy as np


class VirtualGimbal:
    """Digital pan-tilt-zoom that holds a target at frame centre."""

    def __init__(self, width: int, height: int, *, gain: float = 0.25, zoom: float = 1.0,
                 border=cv2.BORDER_REPLICATE):
        self.cx = width / 2.0
        self.cy = height / 2.0
        self.gain = float(gain)      # servo responsiveness (IBVS-style)
        self.zoom = float(zoom)
        self._border = border
        self._sx = self.cx          # smoothed target position (starts centred)
        self._sy = self.cy

    def view(self, img: np.ndarray, target_xy: tuple[float, float] | None) -> np.ndarray:
        """Return ``img`` shifted/zoomed so the target sits at the centre."""
        if target_xy is not None:
            tx, ty = target_xy
            self._sx += self.gain * (tx - self._sx)
            self._sy += self.gain * (ty - self._sy)
        z = self.zoom
        # zoom about the smoothed target, then place it at the image centre
        m = np.array([[z, 0.0, self.cx - z * self._sx],
                      [0.0, z, self.cy - z * self._sy]])
        h, w = img.shape[:2]
        return cv2.warpAffine(img, m, (w, h), borderMode=self._border)

    @property
    def smoothed_center(self) -> tuple[float, float]:
        return (self._sx, self._sy)
