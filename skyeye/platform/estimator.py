"""Perception -> prediction adapter and lead aiming (Phase 1, iteration S4c).

``TargetEstimator`` is the bridge between what the sensors report (a pixel
detection + a range, plus the platform pointing) and the world-frame Kalman
filter. Each frame it:

1. lifts the detection centroid + range into a 3D world point (the inverse
   pinhole projection from ``skyeye.core.geometry``), then steps the filter; or
2. coasts (predict only) when detection or range is missing.

The payoff is ``lead_point()``: the target position extrapolated by the chain
latency. Aiming there instead of at the current estimate is what compensates the
~120 ms pipeline delay (brief section 6) and keeps a fast target in frame.

The estimator tracks in the world frame, which needs range. Without range it
coasts; the image-plane fallback is a separate ``TargetKalman(dim=2)`` config.
"""

from __future__ import annotations

import numpy as np

from skyeye.core.datatypes import Detection
from skyeye.core.geometry import CameraModel, pixel_range_to_world
from skyeye.core.kalman import TargetKalman


class TargetEstimator:
    """World-frame target estimator with latency-compensated lead aiming."""

    def __init__(
        self,
        cam: CameraModel,
        dt: float,
        *,
        latency_s: float,
        model: str = "cv",
        process_std: float = 2.0,
        meas_std: float = 0.3,
        init_cov: float = 1e3,
    ):
        self.cam = cam
        self.dt = float(dt)
        self.latency_s = float(latency_s)
        self.kf = TargetKalman(3, self.dt, model=model, process_std=process_std,
                               meas_std=meas_std, init_cov=init_cov)

    def update(
        self,
        detection: Detection | None,
        range_m: float | None,
        pan: float,
        tilt: float,
    ) -> None:
        """Feed one frame: measure-and-update, or coast if data is missing."""
        if detection is not None and range_m is not None:
            px, py = detection.centroid
            world = pixel_range_to_world(px, py, range_m, pan, tilt, self.cam)
            self.kf.step(world)
        elif self.kf.initialised:
            self.kf.predict()  # coast on the model

    @property
    def ready(self) -> bool:
        return self.kf.initialised

    @property
    def current_point(self) -> np.ndarray:
        """Best estimate of the target's position now (world ENU)."""
        return self.kf.position

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.velocity

    def lead_point(self) -> np.ndarray:
        """Target position extrapolated by the chain latency — the aim point."""
        return self.kf.predict_position(self.latency_s)
