"""Telemetry: the per-frame, per-track CSV contract (change-order v2 section 6).

Base schema (image-plane, multi-object) is shared by both branches; each branch
appends its own columns via ``TelemetryWriter(extra_columns=...)``. Every run is
written in this format and any algorithm change is regression-checked by
replaying recorded runs before it touches hardware.
"""

from skyeye.core.telemetry.logger import BASE_COLUMNS, TelemetryWriter, TrackRecord
from skyeye.core.telemetry.replay import read_run

__all__ = ["BASE_COLUMNS", "TelemetryWriter", "TrackRecord", "read_run"]
