"""Per-frame, per-track telemetry — base schema + branch extensions (C2).

Change-order v2 telemetry contract. The base schema is image-plane and
multi-object: one row per tracked object per frame. Both branches share it:

    frame_idx, t_ms, track_id, cx, cy, vx, vy, area, confidence, n_tracks

Branches append their own columns through ``extra_columns`` (no fork of the
writer):

* branch A (platform): pan_cmd, pan_actual, tilt_cmd, tilt_actual, range_m,
  range_source, state
* branch B (swifts) logs audio activity to a *separate* CSV (see swifts/calls).

This replaces the old world-frame single-target 25-column schema; the
world-frame fields, if still wanted, become a branch-A extension.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path

# Frozen base contract (change-order v2 section 6). Order = CSV header order.
BASE_COLUMNS = [
    "frame_idx",
    "t_ms",
    "track_id",
    "cx",
    "cy",
    "vx",
    "vy",
    "area",
    "confidence",
    "n_tracks",
]


@dataclass
class TrackRecord:
    """One tracked object in one frame (image-plane). Optional fields are
    ``None`` when unknown (e.g. velocity before the filter warms up)."""

    frame_idx: int = 0
    t_ms: float = 0.0
    track_id: int | None = None
    cx: float | None = None
    cy: float | None = None
    vx: float | None = None
    vy: float | None = None
    area: float | None = None
    confidence: float | None = None
    n_tracks: int = 0

    def to_row(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class TelemetryWriter:
    """Streaming CSV writer over the base schema plus optional extra columns.

    >>> with TelemetryWriter("runs/a.csv", extra_columns=["state"]) as w:
    ...     w.write(TrackRecord(frame_idx=0, track_id=0), state="SEARCH")
    """

    def __init__(self, path: str | Path, extra_columns: list[str] | tuple[str, ...] = ()):
        self.path = Path(path)
        self.columns = list(BASE_COLUMNS) + list(extra_columns)
        self._extra = list(extra_columns)
        self._fh = None
        self._writer = None

    def __enter__(self) -> TelemetryWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.columns)
        self._writer.writeheader()
        return self

    def write(self, record: TrackRecord, **extra) -> None:
        if self._writer is None:
            raise RuntimeError("TelemetryWriter used outside its context manager")
        unknown = set(extra) - set(self._extra)
        if unknown:
            raise KeyError(f"extra columns not declared: {sorted(unknown)}")
        row = record.to_row()
        row.update(extra)
        self._writer.writerow({c: ("" if row.get(c) is None else row[c]) for c in self.columns})

    def __exit__(self, *exc) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None
