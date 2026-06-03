"""Telemetry: the per-frame CSV contract (plan section 0.3, brief section 9).

The column schema is frozen in Phase 0 and must not break: every run (sim or
field) writes this format, and every algorithm change is regression-checked by
replaying old runs before it touches hardware.
"""

from skyeye.core.telemetry.logger import CSV_COLUMNS, TelemetryLogger, TelemetryRecord
from skyeye.core.telemetry.replay import read_run

__all__ = ["CSV_COLUMNS", "TelemetryLogger", "TelemetryRecord", "read_run"]
