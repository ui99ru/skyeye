"""Hardware/source-agnostic contracts (plan 0.2; change-order v2).

These Protocols are the *only* seam between the algorithm and where frames come
from. Core code (detector, tracker, prediction) and both branches import these,
never a concrete class. Implementation families plug in behind them:

    SimSensor / SimDetector / SimRangeFinder / SimActuator      — against the sim
    LiveCameraSource / ...        — branch A hardware (real-time)
    VideoFileSource / MOG2Detector — branch B (offline video)

``Source`` is the frame producer shared by both branches; ``RangeFinder`` and
``Actuator`` exist only in branch A (branch B simply does not wire them).
Signatures are stable; ``Sensor`` is kept as a backward-compatible alias of
``Source``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from skyeye.core.datatypes import Detection, Frame, Track, TriggerState


@runtime_checkable
class Source(Protocol):
    """Source of timestamped frames (live camera or video file)."""

    def read(self) -> Frame: ...


# Backward-compatible alias from the single-branch days.
Sensor = Source


@runtime_checkable
class Detector(Protocol):
    """Turns a frame into zero or more detections."""

    def detect(self, frame: Frame) -> list[Detection]: ...


@runtime_checkable
class Tracker(Protocol):
    """Associates detections across frames into tracks with stable ids."""

    def update(self, detections: list[Detection]) -> list[Track]: ...


@runtime_checkable
class RangeFinder(Protocol):
    """Distance to the pointed target in metres, or ``None`` if unavailable."""

    def range(self) -> float | None: ...


@runtime_checkable
class Actuator(Protocol):
    """Pan-tilt mount. Angles in radians (azimuth, elevation)."""

    def command(self, pan: float, tilt: float) -> None: ...

    def state(self) -> tuple[float, float]:
        """Actual (pan, tilt) — may lag the last command."""
        ...


@runtime_checkable
class Trigger(Protocol):
    """Marker trigger — branch C only (active engagement).

    Symmetric with ``Actuator`` (command + state). ``arm`` gates firing behind
    the hardware SAFE / kill-switch; ``fire`` releases one shot (a no-op while
    disarmed). Sim stand-in is ``SimTrigger``; on hardware ``ArduinoTrigger``.
    """

    def fire(self) -> None: ...

    def arm(self, armed: bool) -> None: ...

    def state(self) -> TriggerState: ...
