"""Internal label schema for curated drone datasets (branch C, P1).

One common representation every dataset adapter targets, so the detector/tracker
evaluation is dataset-agnostic. A label is a per-frame axis-aligned box in
pixels, **top-left xywh** (matching ``Detection.bbox`` in the core). Stored as one
CSV per clip — ``<clip>.labels.csv`` with header ``frame,track_id,x,y,w,h,cls``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

LABEL_HEADER = ["frame", "track_id", "x", "y", "w", "h", "cls"]


@dataclass(frozen=True)
class LabelBox:
    """One labelled box. ``(x, y)`` is the top-left corner in pixels."""

    frame: int
    x: float
    y: float
    w: float
    h: float
    cls: str = "drone"
    track_id: int = 0

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    @property
    def area(self) -> float:
        return self.w * self.h


def write_labels(path: str | Path, boxes) -> Path:
    """Write boxes to ``<clip>.labels.csv``; returns the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(LABEL_HEADER)
        for b in boxes:
            w.writerow([b.frame, b.track_id, f"{b.x:.1f}", f"{b.y:.1f}",
                        f"{b.w:.1f}", f"{b.h:.1f}", b.cls])
    return p


def read_labels(path: str | Path) -> list[LabelBox]:
    """Read boxes back from a label CSV."""
    out: list[LabelBox] = []
    with Path(path).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.append(LabelBox(
                frame=int(row["frame"]), x=float(row["x"]), y=float(row["y"]),
                w=float(row["w"]), h=float(row["h"]), cls=row["cls"],
                track_id=int(row["track_id"])))
    return out
