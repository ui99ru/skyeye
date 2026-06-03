"""TRex output adapter (change-order v2 benchmark, section 9.1).

TRex (background-subtraction mode) exports one CSV per track into a ``data/``
folder, named ``<video>_id<N>.csv``. Columns of interest:

    frame, ..., X (cm), Y (cm), ..., missing, ...

With no calibration TRex sets ``cm_per_pixel = 1``, so the ``X (cm)`` / ``Y (cm)``
values are pixels. ``missing`` flags frames where the individual was not seen
(interpolated) — dropped by default. The track id comes from the filename.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

Track = tuple[int, int, float, float]  # frame_idx, track_id, cx, cy

_ID_RE = re.compile(r"_id(\d+)\.csv$")


def load_trex_tracks(
    data_dir: str | Path,
    video_stem: str | None = None,
    *,
    drop_missing: bool = True,
) -> list[Track]:
    """Load TRex per-track CSVs from ``data_dir`` into the common track format.

    ``video_stem`` filters to one clip (e.g. ``"2026-06-03 19-54-25"``); ``None``
    loads every ``*_id*.csv``. Rows flagged ``missing`` are skipped when
    ``drop_missing`` (they are interpolated, not real detections).
    """
    data_dir = Path(data_dir)
    pattern = f"{video_stem}_id*.csv" if video_stem else "*_id*.csv"
    out: list[Track] = []
    for path in sorted(data_dir.glob(pattern)):
        m = _ID_RE.search(path.name)
        if not m:
            continue
        tid = int(m.group(1))
        with path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if drop_missing and _as_float(row.get("missing"), 0.0) != 0.0:
                    continue
                try:
                    frame = int(float(row["frame"]))
                    cx = float(row["X (cm)"])
                    cy = float(row["Y (cm)"])
                except (KeyError, ValueError, TypeError):
                    continue
                out.append((frame, tid, cx, cy))
    return out


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
