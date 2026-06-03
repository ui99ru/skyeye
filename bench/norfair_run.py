"""Run Norfair on exported detections (bench reference tracker).

Standalone — imports only numpy + norfair, NO skyeye (it runs in the separate
bench venv where Norfair is installed; project .venv stays clean). Reads
``detections.csv`` (frame_idx, cx, cy, ...) and writes tracks in the common
format ``frame_idx, track_id, cx, cy``.

    <bench-venv-python> bench/norfair_run.py <detections.csv> <out_tracks.csv>

Params chosen to mirror SkyEye's tracker for a fair comparison: distance gate
60 px (~ max_distance), initialization_delay 2 (~ min_hits 3).
"""

import csv
import sys
from collections import defaultdict

import numpy as np
from norfair import Detection, Tracker


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python bench/norfair_run.py <detections.csv> <out_tracks.csv>")
        raise SystemExit(2)
    det_csv, out_csv = sys.argv[1], sys.argv[2]

    by_frame: dict[int, list[tuple[float, float]]] = defaultdict(list)
    max_frame = 0
    with open(det_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fi = int(row["frame_idx"])
            by_frame[fi].append((float(row["cx"]), float(row["cy"])))
            max_frame = max(max_frame, fi)

    tracker = Tracker(distance_function="euclidean", distance_threshold=60,
                      initialization_delay=2, hit_counter_max=10)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_idx", "track_id", "cx", "cy"])
        for fi in range(max_frame + 1):
            dets = [Detection(points=np.array([[cx, cy]])) for cx, cy in by_frame.get(fi, [])]
            for obj in tracker.update(detections=dets):
                est = obj.estimate[0]
                w.writerow([fi, obj.id, float(est[0]), float(est[1])])
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
