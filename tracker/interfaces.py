"""Hardware-agnostic contracts (plan section 0.2).

These four Protocols are the *only* seam between the control algorithm and the
world it acts on. ``prediction`` + ``control`` + ``state_machine`` import these,
never a concrete class. Two implementation families plug in behind them:

    SimSensor / SimDetector / SimRangeFinder / SimActuator   — against the sim
    PiSensor  / YoloDetector / LidarRangeFinder / ServoActuator — against hardware

This is what lets the same control code run in the digital twin and on the rig.
Locked in Phase 0; do not change the signatures.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from tracker.datatypes import Detection, Frame


@runtime_checkable
class Sensor(Protocol):
    """Source of timestamped frames."""

    def read(self) -> Frame: ...


@runtime_checkable
class Detector(Protocol):
    """Turns a frame into zero or more detections."""

    def detect(self, frame: Frame) -> list[Detection]: ...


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
