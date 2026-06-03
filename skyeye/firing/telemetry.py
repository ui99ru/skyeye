"""Branch-C telemetry: firing columns + per-run JSON metadata (brief §10).

Composed onto the shared schema and the branch-A platform columns, never forking
the writer:

    TelemetryWriter(path, extra_columns=PLATFORM_EXTRA_COLUMNS + FIRING_EXTRA_COLUMNS)

``fire_state`` is distinct from the platform ``state`` column (the latter is the
camera-pointing supervisor; this is the fire-control machine). ``RunMeta`` is the
one-JSON-per-run sidecar the brief asks for (profile, distance, hits/shots).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

FIRING_EXTRA_COLUMNS = [
    "intercept_x",
    "intercept_y",
    "intercept_z",
    "intercept_t",
    "fire_state",
    "fired",
]


@dataclass
class RunMeta:
    """Per-run metadata sidecar (brief §10 JSON block)."""

    target_profile: str
    distance_m: float
    hits: int
    shots: int
    weather: str = "sim"
    notes: str = ""
    date: str = ""

    def write(self, csv_path: str | Path) -> Path:
        """Write ``<run>_meta.json`` next to the run's CSV; returns its path."""
        csv_path = Path(csv_path)
        meta_path = csv_path.with_name(csv_path.stem + "_meta.json")
        data = asdict(self)
        if not data["date"]:
            data["date"] = datetime.now().strftime("%Y-%m-%d")
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return meta_path
