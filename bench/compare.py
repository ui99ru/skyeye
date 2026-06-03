"""Compare two track sets without ground truth (mutual-agreement metrics).

Reference trackers (TRex, idtracker.ai) and SkyEye produce tracks over the same
clip. Without hand labels we cannot compute MOTA/IDF1 directly, so we measure
**agreement**: do the two trackers see the same objects in the same places at
the same times?

Track format (both sides): a list of ``(frame_idx, track_id, cx, cy)`` tuples.
``load_skyeye_tracks`` reads our telemetry CSV; a reference tracker is added by
writing an adapter that emits the same tuples (see ``bench/adapters``).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

Track = tuple[int, int, float, float]  # frame_idx, track_id, cx, cy


def load_skyeye_tracks(csv_path: str | Path) -> list[Track]:
    """Load SkyEye track rows from a telemetry CSV."""
    from skyeye.core.telemetry import read_run

    out: list[Track] = []
    for r in read_run(csv_path):
        if r.get("track_id") is not None:
            out.append((int(r["frame_idx"]), int(r["track_id"]), float(r["cx"]), float(r["cy"])))
    return out


def load_simple_tracks(csv_path: str | Path) -> list[Track]:
    """Load a 4-column ``frame_idx,track_id,cx,cy`` track CSV (our + adapter export)."""
    import csv

    out: list[Track] = []
    with Path(csv_path).open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append((int(r["frame_idx"]), int(r["track_id"]),
                        float(r["cx"]), float(r["cy"])))
    return out


def _by_frame(points: list[Track]) -> dict[int, list[tuple[int, float, float]]]:
    d: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for f, tid, cx, cy in points:
        d[f].append((tid, cx, cy))
    return d


def compare(a: list[Track], b: list[Track], *, max_match_dist: float = 30.0) -> dict:
    """Mutual-agreement metrics between track sets ``a`` (ours) and ``b`` (ref).

    Per frame, points are matched one-to-one by the Hungarian algorithm and
    accepted within ``max_match_dist`` px. Reports how much of each side is
    matched, the mean matched distance, and how well the per-frame object counts
    track each other.
    """
    fa, fb = _by_frame(a), _by_frame(b)
    frames = sorted(set(fa) | set(fb))

    matched = 0
    total_a = total_b = 0
    dists: list[float] = []
    counts_a, counts_b = [], []

    for f in frames:
        pa, pb = fa.get(f, []), fb.get(f, [])
        total_a += len(pa)
        total_b += len(pb)
        counts_a.append(len(pa))
        counts_b.append(len(pb))
        if pa and pb:
            cost = np.array([[np.hypot(ax - bx, ay - by) for _, bx, by in pb]
                             for _, ax, ay in pa])
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols, strict=True):
                if cost[i, j] <= max_match_dist:
                    matched += 1
                    dists.append(float(cost[i, j]))

    ca, cb = np.array(counts_a, float), np.array(counts_b, float)
    count_corr = (
        float(np.corrcoef(ca, cb)[0, 1])
        if len(ca) > 1 and ca.std() > 0 and cb.std() > 0 else None
    )
    return {
        "frames": len(frames),
        "points_a": total_a,
        "points_b": total_b,
        "tracks_a": len({tid for _, tid, _, _ in a}),
        "tracks_b": len({tid for _, tid, _, _ in b}),
        "matched": matched,
        "match_frac_a": matched / total_a if total_a else 0.0,
        "match_frac_b": matched / total_b if total_b else 0.0,
        "mean_match_dist_px": float(np.mean(dists)) if dists else None,
        "count_corr": count_corr,
    }
