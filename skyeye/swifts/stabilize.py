"""Camera ego-motion stabilization (frame normalization).

Wraps any ``Source`` and warps each frame back into the first frame's coordinates,
so the background becomes static and MOG2 background subtraction works on shaky or
operator-tracked footage — not just tripod clips. This is the preprocessing that
unlocks most real drone videos (where the camera pans to follow the target).

How: estimate the dominant inter-frame motion from background features
(Shi-Tomasi + Lucas-Kanade optical flow → ``estimateAffinePartial2D`` with RANSAC),
accumulate it, and warp the current frame by the inverse. RANSAC locks onto the
*background* (the many static features), not the small fast drone, so even
follow-the-drone footage is compensated: the background snaps still and the drone
becomes the moving foreground the detector wants.

It is a ``Source`` itself (same ``read``/``frames`` seam), so it drops in front of
the existing detector/tracker unchanged: ``StabilizedSource(VideoFileSource(path))``.

Limitation: this locks to the first frame, so a very long sustained pan eventually
drifts content off-canvas — fine for the few-second flyby clips this targets;
trajectory-smoothing (keep slow intentional pan) is a future mode.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from skyeye.core.datatypes import Frame


def estimate_affine(prev_gray: np.ndarray, cur_gray: np.ndarray, *,
                    max_corners: int = 200, quality: float = 0.01,
                    min_distance: float = 30.0) -> np.ndarray | None:
    """Dominant 2x3 affine (rotation+translation+scale) mapping prev -> cur, or None."""
    pts0 = cv2.goodFeaturesToTrack(prev_gray, max_corners, quality, min_distance, blockSize=3)
    if pts0 is None or len(pts0) < 6:
        return None
    pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts0, None)
    if pts1 is None:
        return None
    ok = status.ravel() == 1
    good0, good1 = pts0[ok], pts1[ok]
    if len(good0) < 6:
        return None
    m, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC)
    return m  # 2x3 or None


class StabilizedSource:
    """``Source`` wrapper that stabilizes each frame to the first frame."""

    def __init__(self, inner, *, max_corners: int = 200, quality: float = 0.01,
                 min_distance: float = 30.0, border=cv2.BORDER_REPLICATE):
        self.inner = inner
        self.fps = getattr(inner, "fps", 30.0)
        self._kw = dict(max_corners=max_corners, quality=quality, min_distance=min_distance)
        self._border = border
        self._prev_gray: np.ndarray | None = None
        self._cum = np.eye(3)  # frame0 -> frame_k

    def read(self) -> Frame:
        frame = self.inner.read()
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None:  # first frame is the reference
            self._prev_gray = gray
            return frame
        m = estimate_affine(self._prev_gray, gray, **self._kw)
        self._prev_gray = gray
        if m is not None:
            step = np.vstack([m, [0.0, 0.0, 1.0]])
            self._cum = step @ self._cum
        warp = np.linalg.inv(self._cum)[:2]
        stabilized = cv2.warpAffine(frame.image, warp, (frame.width, frame.height),
                                    borderMode=self._border)
        return Frame(timestamp_ms=frame.timestamp_ms, width=frame.width,
                     height=frame.height, image=stabilized)

    def frames(self) -> Iterator[Frame]:
        while True:
            try:
                yield self.read()
            except StopIteration:
                return

    def close(self) -> None:
        if hasattr(self.inner, "close"):
            self.inner.close()

    def __enter__(self) -> StabilizedSource:
        if hasattr(self.inner, "__enter__"):
            self.inner.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
