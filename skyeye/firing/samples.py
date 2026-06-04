"""Per-clip metadata sidecars for the video assessor.

A real clip can't be assessed without two facts the pixels don't carry: the
drone's true **wingspan** (to turn apparent size into range) and the camera's
**FOV** (and elevation). Each video therefore gets a sibling JSON manifest, e.g.
``samples/flyby.mp4`` + ``samples/flyby.json``:

    {"wingspan_m": 1.2, "hfov_deg": 60, "cam_tilt_deg": 8,
     "license": "CC-BY-4.0", "source": "https://...", "notes": "Skywalker X5"}

``main_assess.py`` loads it automatically (explicit CLI flags override).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WINGSPAN_M = 0.85
DEFAULT_HFOV_DEG = 66.0
DEFAULT_CAM_TILT_DEG = 0.0


@dataclass(frozen=True)
class ClipManifest:
    wingspan_m: float = DEFAULT_WINGSPAN_M
    hfov_deg: float = DEFAULT_HFOV_DEG
    cam_tilt_deg: float = DEFAULT_CAM_TILT_DEG
    license: str = ""
    source: str = ""
    notes: str = ""


def manifest_path(video_path: str | Path) -> Path:
    """The sidecar JSON path for a video (``foo.mp4`` -> ``foo.json``)."""
    return Path(video_path).with_suffix(".json")


def load_manifest(video_path: str | Path) -> ClipManifest | None:
    """Load the sidecar manifest if present, filling defaults for missing keys."""
    path = manifest_path(video_path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {f: data[f] for f in ClipManifest.__dataclass_fields__ if f in data}
    return ClipManifest(**known)
