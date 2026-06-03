"""Minimal stand-in implementations of the four interfaces (Phase 0 DoD).

These exist only to prove the pipeline wiring and telemetry contract before the
real sim (Phase 1, iterations S1-S5) and hardware (Phase 3) arrive. They carry
no physics: the detector sweeps a fake target across the frame, the actuator is
a one-pole lag. Replaced wholesale later — nothing depends on them but
``main.py``.
"""

from __future__ import annotations

import numpy as np

from skyeye.core.datatypes import Detection, Frame
from skyeye.core.geometry import CameraModel


class StubSensor:
    """Emits empty frames at a fixed period, advancing a clock."""

    def __init__(self, cam: CameraModel, fps: float):
        self._cam = cam
        self._dt_ms = 1000.0 / fps
        self._t = 0.0

    def read(self) -> Frame:
        frame = Frame(timestamp_ms=self._t, width=self._cam.width, height=self._cam.height)
        self._t += self._dt_ms
        return frame


class StubDetector:
    """Reports one fake target sweeping left->right across the frame."""

    def __init__(self, cam: CameraModel, sweep_ms: float = 2000.0, bbox_px: float = 30.0):
        self._cam = cam
        self._sweep_ms = sweep_ms
        self._bbox = bbox_px

    def detect(self, frame: Frame) -> list[Detection]:
        phase = (frame.timestamp_ms % self._sweep_ms) / self._sweep_ms
        cx = phase * self._cam.width
        cy = self._cam.height / 2.0
        x = cx - self._bbox / 2.0
        y = cy - self._bbox / 2.0
        return [Detection(bbox=(x, y, self._bbox, self._bbox), confidence=0.9, class_name="drone")]


class StubRangeFinder:
    """Constant range."""

    def __init__(self, range_m: float = 30.0):
        self._range = range_m

    def range(self) -> float | None:
        return self._range


class StubActuator:
    """First-order lag toward the commanded angles (no real dynamics)."""

    def __init__(self, alpha: float = 0.5):
        self._alpha = alpha
        self._pan = 0.0
        self._tilt = 0.0
        self._cmd_pan = 0.0
        self._cmd_tilt = 0.0

    def command(self, pan: float, tilt: float) -> None:
        self._cmd_pan = pan
        self._cmd_tilt = tilt

    def state(self) -> tuple[float, float]:
        self._pan += self._alpha * (self._cmd_pan - self._pan)
        self._tilt += self._alpha * (self._cmd_tilt - self._tilt)
        return self._pan, self._tilt


def fake_target_world(detection: Detection, rng: float, pan: float, tilt: float,
                      cam: CameraModel) -> np.ndarray:
    """Back-project a detection centroid at range into a world point.

    Used by the stub 'algorithm' so the pipeline actually exercises geometry.
    """
    from skyeye.core.geometry import pixel_range_to_world

    px, py = detection.centroid
    return pixel_range_to_world(px, py, rng, pan, tilt, cam)
