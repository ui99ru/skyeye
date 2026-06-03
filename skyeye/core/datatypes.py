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


@dataclass
class Track:
    """A tracked object across frames (image-plane), with a stable id.

    Maintained by the multi-object tracker (``skyeye.core.tracker``). ``vx, vy``
    are a per-frame constant-velocity estimate used for gating/prediction;
    ``time_since_update`` counts frames since the last matched detection.
    """

    id: int
    cx: float
    cy: float
    bbox: tuple[float, float, float, float]
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    confirmed: bool = False

    @property
    def centroid(self) -> tuple[float, float]:
        return (self.cx, self.cy)

    def predicted_centroid(self) -> tuple[float, float]:
        """Constant-velocity one-step prediction, for association gating."""
        return (self.cx + self.vx, self.cy + self.vy)


@dataclass(frozen=True)
class TriggerState:
    """Reported state of a marker trigger (branch C — active engagement).

    ``armed`` mirrors the hardware SAFE/kill-switch: when ``False`` the trigger
    refuses to fire. ``shots`` is the cumulative count; ``last_fire_t_ms`` is the
    timestamp of the most recent shot (``None`` before the first).
    """

    armed: bool = False
    shots: int = 0
    last_fire_t_ms: float | None = None
