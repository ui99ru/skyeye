"""Tune the tracker's max_age against the Norfair benchmark (bench).

Norfair fragments less than SkyEye because it coasts longer. This re-runs the
SkyEye tracker over the SAME exported detections at several ``max_age`` values
(no video re-processing) and reports, per value: distinct track count (lower =
less fragmentation), agreement with Norfair (match_frac, count_corr), and total
points (a rising point count = phantom/ghost tracks from coasting too long).
Pick the max_age that approaches Norfair's fragment count while agreement holds.

    python -m bench.tune_max_age <detections.csv> <norfair_tracks.csv>
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict

from bench.compare import compare, load_simple_tracks
from skyeye.core.datatypes import Detection
from skyeye.core.tracker import MultiObjectTracker

MAX_AGES = [10, 20, 30, 45, 60, 90]


def _load_detections(path: str):
    by_frame: dict[int, list[tuple[float, float, float, float]]] = defaultdict(list)
    max_frame = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            fi = int(r["frame_idx"])
            by_frame[fi].append((float(r["cx"]), float(r["cy"]),
                                 float(r["w"]), float(r["h"])))
            max_frame = max(max_frame, fi)
    return by_frame, max_frame


def _run_tracker(by_frame, max_frame, *, max_age, fps=30.0):
    trk = MultiObjectTracker(dt=1.0 / fps, max_distance=60, min_hits=3, max_age=max_age)
    out = []
    for fi in range(max_frame + 1):
        dets = [Detection(bbox=(cx - w / 2, cy - h / 2, w, h), confidence=1.0)
                for cx, cy, w, h in by_frame.get(fi, [])]
        for t in trk.update(dets):
            out.append((fi, t.id, t.cx, t.cy))
    return out


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python -m bench.tune_max_age <detections.csv> <norfair_tracks.csv>")
        raise SystemExit(2)
    by_frame, max_frame = _load_detections(sys.argv[1])
    norfair = load_simple_tracks(sys.argv[2])
    n_norfair = len({tid for _, tid, _, _ in norfair})

    print(f"Norfair reference: {n_norfair} tracks, {len(norfair)} points")
    print(f"{'max_age':>8} {'tracks':>7} {'points':>7} {'match_a':>8} {'count_corr':>11}")
    for ma in MAX_AGES:
        ours = _run_tracker(by_frame, max_frame, max_age=ma)
        n_tracks = len({tid for _, tid, _, _ in ours})
        m = compare(ours, norfair, max_match_dist=15.0)
        print(f"{ma:>8} {n_tracks:>7} {len(ours):>7} "
              f"{m['match_frac_a']:>8.3f} {m['count_corr']:>11.3f}")


if __name__ == "__main__":
    main()
