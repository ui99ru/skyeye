"""Read telemetry CSV back into records (plan section 0.3).

Replay is the regression mechanism: load a recorded run, push it back through
the algorithm with new parameters, compare tracking quality — no hardware
re-run. This module just does the load + type coercion; the re-run harness is
built on top in later phases.
"""

from __future__ import annotations

import csv
from pathlib import Path

from skyeye.core.telemetry.logger import _ATTR_BY_COL, TelemetryRecord

# Type of each record attribute, for coercing CSV strings back. ``from __future__
# import annotations`` stringifies the dataclass hints, so we declare kinds here.
_BOOL_ATTRS = {"detected", "alert_raised"}
_STR_ATTRS = {"obj_class", "range_source", "state"}
# everything else is a float-or-None


def _coerce(attr: str, raw: str):
    if attr in _STR_ATTRS:
        return raw if raw != "" else None
    if attr in _BOOL_ATTRS:
        return raw == "True"
    # numeric
    if raw == "":
        return None
    return float(raw)


def read_run(path: str | Path) -> list[TelemetryRecord]:
    """Load a run CSV into a list of :class:`TelemetryRecord`."""
    path = Path(path)
    records: list[TelemetryRecord] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            kwargs = {}
            for col, raw in row.items():
                attr = _ATTR_BY_COL[col]
                kwargs[attr] = _coerce(attr, raw)
            records.append(TelemetryRecord(**kwargs))
    return records
