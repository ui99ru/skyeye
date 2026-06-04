"""Label-derived quality gate for curated clips (branch C, P1).

Encodes the acceptance filters learned when 10 YouTube clips proved unusable
(``docs/dataset_plan.md`` §1): a clip needs labels, and the target must be
*resolvable* (>= ``min_px``) yet not *frame-filling* (otherwise size-based range
saturates the floor — exactly what happened on the close fly-bys).

POV (ground observer vs onboard FPV), burned-in overlays, and background clutter
cannot be derived from boxes alone — those remain manual manifest flags. This gate
covers the geometry/coverage criteria automatically.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from skyeye.datasets.schema import LabelBox


@dataclass
class QualityVerdict:
    ok: bool
    reasons: list[str]
    stats: dict


def assess_clip(boxes: list[LabelBox], frame_w: int, frame_h: int, *,
                min_px: float = 15.0, max_frame_frac: float = 0.5,
                min_labeled_frames: int = 10) -> QualityVerdict:
    """Pass/quarantine a clip from its labels + frame size.

    ``min_px`` is the smallest acceptable median min-dimension (a clip whose drone
    is essentially sub-pixel is hopeless for MOG2). ``max_frame_frac`` caps the
    largest box area as a fraction of the frame (range-floor degeneracy above it).
    Pass ``frame_w/h <= 0`` to skip the frame-fill check (size unknown).
    """
    if not boxes:
        return QualityVerdict(False, ["no labels"], {"n_boxes": 0})

    frames = sorted({b.frame for b in boxes})
    min_dims = [min(b.w, b.h) for b in boxes]
    med_min = statistics.median(min_dims)
    have_size = frame_w > 0 and frame_h > 0
    max_frac = max(b.area / (frame_w * frame_h) for b in boxes) if have_size else 0.0

    reasons: list[str] = []
    if len(frames) < min_labeled_frames:
        reasons.append(f"too few labeled frames ({len(frames)}<{min_labeled_frames})")
    if med_min < min_px:
        reasons.append(f"target too small (median min-dim {med_min:.0f}<{min_px:.0f} px)")
    if have_size and max_frac > max_frame_frac:
        reasons.append(
            f"target frame-filling (max {max_frac:.0%}>{max_frame_frac:.0%}) — range floors")

    stats = {
        "n_boxes": len(boxes),
        "n_frames": len(frames),
        "median_min_px": round(med_min, 1),
        "max_frame_frac": round(max_frac, 3) if have_size else None,
    }
    return QualityVerdict(not reasons, reasons or ["ok"], stats)
