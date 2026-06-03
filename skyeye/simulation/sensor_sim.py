"""Camera + detector model (Phase 1, iteration S2).

``SimSensor`` satisfies *both* the ``Sensor`` and ``Detector`` Protocols: it
turns the world ground truth from ``drone_sim`` into the noisy, delayed,
FOV-clipped detections the control algorithm actually receives. Replaced on
hardware by ``PiSensor`` + ``YoloDetector`` behind the same two interfaces.

Models, in order of effect:

1. **Projection** — target world point -> pixel via the pinhole camera, sized
   by ``fx * wingspan / depth``. On the optical axis this is exactly the brief's
   ``px/m = fx / D`` (brief section 3.1), so the digital twin matches the
   feasibility math.
2. **FOV cull** — target behind the camera or off the frame -> no detection.
3. **Noise** — Gaussian centroid jitter, multiplicative bbox-size noise.
4. **Dropout** — per-frame missed-detection probability.
5. **Latency** — the detection handed out is the one computed ``latency_frames``
   ago, modelling the processing lag (brief section 6).

Time is implicit: the control loop calls ``read()`` exactly once per frame, so
the internal frame counter stays in lock-step with the loop. ``angle_provider``
supplies the current platform pointing (e.g. ``actuator.state``) — what the
camera sees depends on where the gimbal looks.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from skyeye.core.datatypes import Detection, Frame
from skyeye.core.geometry import CameraModel, camera_basis


class SimSensor:
    """Sim camera + detector over a precomputed target trajectory.

    ``target_positions`` is an ``(N, 3)`` array of world ENU points sampled at
    the sensor frame rate (build it from ``TargetSim(dt=1/fps).as_arrays()``).
    Once the trajectory is exhausted the sensor reports empty frames.
    """

    def __init__(
        self,
        cam: CameraModel,
        fps: float,
        target_positions: np.ndarray,
        angle_provider: Callable[[], tuple[float, float]] | None = None,
        *,
        wingspan_m: float = 0.85,
        class_name: str = "drone",
        height_ratio: float = 0.35,
        centroid_sigma_px: float = 4.0,
        size_noise_pct: float = 10.0,
        dropout_prob: float = 0.05,
        latency_frames: int = 0,
        seed: int = 0,
    ):
        self.cam = cam
        self.fps = float(fps)
        self._dt_ms = 1000.0 / fps
        self.targets = np.asarray(target_positions, dtype=float)
        self.angle_provider = angle_provider or (lambda: (0.0, 0.0))
        self.wingspan_m = float(wingspan_m)
        self.class_name = class_name
        self.height_ratio = float(height_ratio)
        self.centroid_sigma_px = float(centroid_sigma_px)
        self.size_noise_pct = float(size_noise_pct)
        self.dropout_prob = float(dropout_prob)
        self.latency_frames = int(latency_frames)
        self._rng = np.random.default_rng(seed)

        self._k = 0
        # buffer holds the last latency_frames+1 detection results; when full,
        # buffer[0] is the one delayed by latency_frames.
        self._buffer: deque[list[Detection]] = deque(maxlen=self.latency_frames + 1)

    # --- Sensor ---------------------------------------------------------------

    def read(self) -> Frame:
        t_ms = self._k * self._dt_ms
        self._buffer.append(self._project_current())
        self._k += 1
        return Frame(timestamp_ms=t_ms, width=self.cam.width, height=self.cam.height)

    # --- Detector -------------------------------------------------------------

    def detect(self, frame: Frame) -> list[Detection]:
        # not warmed up yet -> nothing to hand out
        if len(self._buffer) <= self.latency_frames:
            return []
        return self._buffer[0]

    # --- internals ------------------------------------------------------------

    def _project_current(self) -> list[Detection]:
        if self._k >= len(self.targets):
            return []
        pos = self.targets[self._k]
        pan, tilt = self.angle_provider()
        right, down, forward = camera_basis(pan, tilt)

        zc = float(pos @ forward)
        if zc <= 0.0:  # behind the camera
            return []
        xc = float(pos @ right)
        yc = float(pos @ down)
        px = self.cam.cx + self.cam.fx * xc / zc
        py = self.cam.cy + self.cam.fy * yc / zc
        if not (0.0 <= px <= self.cam.width and 0.0 <= py <= self.cam.height):
            return []  # outside the frame

        # angular size -> pixels; on-axis this equals fx * wingspan / range
        width = self.cam.fx * self.wingspan_m / zc
        height = width * self.height_ratio

        if self.dropout_prob > 0.0 and self._rng.random() < self.dropout_prob:
            return []

        if self.centroid_sigma_px > 0.0:
            px += self._rng.normal(0.0, self.centroid_sigma_px)
            py += self._rng.normal(0.0, self.centroid_sigma_px)
        if self.size_noise_pct > 0.0:
            scale = 1.0 + self._rng.normal(0.0, self.size_noise_pct / 100.0)
            width *= max(scale, 0.1)
            height *= max(scale, 0.1)

        # confidence falls off as the target shrinks toward YOLO's limit (~20 px)
        confidence = float(np.clip(width / 40.0, 0.30, 0.99))
        bbox = (px - width / 2.0, py - height / 2.0, width, height)
        return [Detection(bbox=bbox, confidence=confidence, class_name=self.class_name)]
