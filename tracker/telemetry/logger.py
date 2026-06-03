"""Per-frame telemetry record and CSV writer.

The CSV column order (``CSV_COLUMNS``) is the frozen contract from brief
section 9. ``TelemetryRecord`` field names are Python-safe; the only divergence
from the column names is ``obj_class`` <-> ``class`` (a reserved word). The two
lists ``CSV_COLUMNS`` and ``_ATTRS`` stay positionally aligned.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path

# Frozen contract — brief section 9. Order matters: it is the CSV header.
CSV_COLUMNS = [
    "timestamp_ms",
    "detected",
    "class",
    "confidence",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "range_m",
    "range_source",
    "world_x",
    "world_y",
    "world_z",
    "kalman_x",
    "kalman_y",
    "kalman_z",
    "kalman_vx",
    "kalman_vy",
    "kalman_vz",
    "pan_cmd",
    "tilt_cmd",
    "pan_actual",
    "tilt_actual",
    "state",
    "alert_raised",
]

# Python attribute names, positionally aligned with CSV_COLUMNS.
_ATTRS = [c if c != "class" else "obj_class" for c in CSV_COLUMNS]
_ATTR_BY_COL = dict(zip(CSV_COLUMNS, _ATTRS, strict=True))


@dataclass
class TelemetryRecord:
    """One logged frame. Optional fields are ``None`` when not applicable
    (e.g. no detection -> bbox/range/world all ``None``)."""

    timestamp_ms: float = 0.0
    detected: bool = False
    obj_class: str | None = None
    confidence: float | None = None
    bbox_x: float | None = None
    bbox_y: float | None = None
    bbox_w: float | None = None
    bbox_h: float | None = None
    range_m: float | None = None
    range_source: str | None = None  # "lidar" | "size" | None
    world_x: float | None = None
    world_y: float | None = None
    world_z: float | None = None
    kalman_x: float | None = None
    kalman_y: float | None = None
    kalman_z: float | None = None
    kalman_vx: float | None = None
    kalman_vy: float | None = None
    kalman_vz: float | None = None
    pan_cmd: float | None = None
    tilt_cmd: float | None = None
    pan_actual: float | None = None
    tilt_actual: float | None = None
    state: str = "STANDBY"
    alert_raised: bool = False

    def to_row(self) -> dict[str, str]:
        """Render to a CSV-column-keyed dict; ``None`` -> empty string."""
        row = {}
        for col in CSV_COLUMNS:
            value = getattr(self, _ATTR_BY_COL[col])
            row[col] = "" if value is None else str(value)
        return row


# Field type lookup for coercion on read-back (used by replay).
_FIELD_TYPE = {f.name: f.type for f in fields(TelemetryRecord)}


class TelemetryLogger:
    """Streaming CSV writer. Use as a context manager.

    >>> with TelemetryLogger("runs/foo.csv") as log:
    ...     log.write(TelemetryRecord(timestamp_ms=0.0, state="SEARCH"))
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = None
        self._writer = None

    def __enter__(self) -> TelemetryLogger:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=CSV_COLUMNS)
        self._writer.writeheader()
        return self

    def write(self, record: TelemetryRecord) -> None:
        if self._writer is None:
            raise RuntimeError("TelemetryLogger used outside its context manager")
        self._writer.writerow(record.to_row())

    def __exit__(self, *exc) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None
