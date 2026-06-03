"""Rangefinder model (Phase 1, iteration S4a).

``SimRangeFinder`` satisfies the ``RangeFinder`` Protocol. It models a narrow-beam
laser rangefinder (TFmini Plus class) bore-sighted with the camera: it returns
the slant distance to the target only when the target sits inside the beam and
within range, otherwise ``None``. Replaced on hardware by ``LidarRangeFinder``
behind the same interface; its measured error (iteration H2) flows back via
``params.yaml`` (``range_error_pct``).

The world-frame Kalman filter (S4b) needs this range to turn a pixel bearing into
a 3D world point. Without it the filter falls back to the image plane.

**Timing contract:** like ``SimSensor``, ``range()`` advances an internal frame
counter and must be called once per frame, in step with the rest of the loop.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from skyeye.core.geometry import camera_basis


class SimRangeFinder:
    """Sim narrow-beam rangefinder over a precomputed target trajectory.

    ``target_positions`` is the same ``(N, 3)`` world-ENU array fed to
    ``SimSensor``. ``angle_provider`` gives the live platform pointing (the beam
    direction); the target is measured only if it lies within ``beam_deg`` of the
    bore and inside ``max_range_m``.
    """

    def __init__(
        self,
        target_positions: np.ndarray,
        angle_provider: Callable[[], tuple[float, float]] | None = None,
        *,
        error_pct: float = 5.0,
        beam_deg: float = 2.0,
        max_range_m: float = 60.0,
        seed: int = 0,
    ):
        self.targets = np.asarray(target_positions, dtype=float)
        self.angle_provider = angle_provider or (lambda: (0.0, 0.0))
        self.error_pct = float(error_pct)
        self.beam_deg = float(beam_deg)
        self.max_range_m = float(max_range_m)
        self._rng = np.random.default_rng(seed)
        self._k = 0

    def range(self) -> float | None:
        if self._k >= len(self.targets):
            self._k += 1
            return None
        pos = self.targets[self._k]
        self._k += 1

        true_range = float(np.linalg.norm(pos))
        if true_range <= 0.0 or true_range > self.max_range_m:
            return None

        pan, tilt = self.angle_provider()
        _, _, forward = camera_basis(pan, tilt)
        cos_off = float(pos @ forward) / true_range  # cos angle between bore and target
        if cos_off <= 0.0:  # behind the platform
            return None
        offset_deg = np.degrees(np.arccos(np.clip(cos_off, -1.0, 1.0)))
        if offset_deg > self.beam_deg / 2.0:  # target outside the beam
            return None

        if self.error_pct > 0.0:
            return true_range * (1.0 + self._rng.normal(0.0, self.error_pct / 100.0))
        return true_range
