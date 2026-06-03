"""Plain data carried across the pipeline boundaries.

These types are the payloads the interface Protocols (``skyeye.core.interfaces``)
produce and consume. Kept dependency-light (no OpenCV) so the contract holds
in pure simulation as well as on hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    """One camera frame plus its capture timestamp.

    ``image`` is optional: in pure simulation the sensor reports only geometry
    (timestamp + dimensions) and the detector reads from ground truth, so no
    pixel buffer exists. On hardware ``image`` is the captured ndarray.
    """

    timestamp_ms: float
    width: int
    height: int
    image: np.ndarray | None = None


@dataclass(frozen=True)
class Detection:
    """A detected object in image coordinates.

    ``bbox`` is ``(x, y, w, h)`` with ``(x, y)`` the top-left corner in pixels.
    """

    bbox: tuple[float, float, float, float]
    confidence: float
    class_name: str | None = None

    @property
    def centroid(self) -> tuple[float, float]:
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)
