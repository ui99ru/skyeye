"""Frame sources for branch B (change-order v2, C6).

Both implement the core ``Source`` interface (``read() -> Frame``), so the same
core detector + tracker run over a recorded clip exactly as over a live camera:

* ``VideoFileSource`` — frames from a video file (OpenCV ``VideoCapture``).
* ``FramesSource`` — frames from an in-memory list (generated/synthetic clips,
  testing).

``read()`` returns the next ``Frame`` and raises ``StopIteration`` at end of
stream; ``frames()`` is the convenient generator. Timestamps are derived from
the frame index and the source frame rate.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from skyeye.core.datatypes import Frame


class FramesSource:
    """Source over an in-memory sequence of BGR ndarrays."""

    def __init__(self, images: list[np.ndarray], fps: float = 30.0):
        self._images = images
        self.fps = float(fps)
        self._i = 0

    def read(self) -> Frame:
        if self._i >= len(self._images):
            raise StopIteration
        img = self._images[self._i]
        h, w = img.shape[:2]
        frame = Frame(timestamp_ms=self._i * 1000.0 / self.fps, width=w, height=h, image=img)
        self._i += 1
        return frame

    def frames(self) -> Iterator[Frame]:
        while True:
            try:
                yield self.read()
            except StopIteration:
                return


class VideoFileSource:
    """Source over a video file via OpenCV ``VideoCapture``."""

    def __init__(self, path: str | Path, fps_override: float | None = None):
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise OSError(f"cannot open video: {self.path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps_override) if fps_override else (fps if fps > 0 else 30.0)
        self._i = 0

    def read(self) -> Frame:
        ok, img = self._cap.read()
        if not ok:
            raise StopIteration
        h, w = img.shape[:2]
        frame = Frame(timestamp_ms=self._i * 1000.0 / self.fps, width=w, height=h, image=img)
        self._i += 1
        return frame

    def frames(self) -> Iterator[Frame]:
        while True:
            try:
                yield self.read()
            except StopIteration:
                return

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoFileSource:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
