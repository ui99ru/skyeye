"""Read telemetry CSV back into rows (plan 0.3; change-order v2).

Replay is the regression mechanism: load a recorded run, push it back through
the algorithm with new parameters, compare tracking quality — no hardware
re-run. With the extensible schema (base + branch columns) a row is a plain
dict; values are coerced back from text:

    "" -> None,  integer-looking -> int,  otherwise numeric -> float,  else str
"""

from __future__ import annotations

import csv
from pathlib import Path


def _coerce(raw: str):
    if raw == "":
        return None
    try:
        if "." not in raw and "e" not in raw.lower():
            return int(raw)
        return float(raw)
    except ValueError:
        return raw


def read_run(path: str | Path) -> list[dict]:
    """Load a run CSV into a list of column-keyed dicts (typed values)."""
    path = Path(path)
    rows: list[dict] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k: _coerce(v) for k, v in row.items()})
    return rows
