"""Export per-frame MOG2 detections + SkyEye tracks for a clip (bench).

Writes two CSVs so a reference tracker can be fed the SAME detections as SkyEye
(isolating the tracker/association layer in the comparison):

* ``detections.csv`` — frame_idx, cx, cy, w, h   (one row per detection)
* ``ours_tracks.csv`` — frame_idx, track_id, cx, cy   (SkyEye tracker on those)

    python -m bench.export_detections <video> <out_dir>
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from skyeye.core.detector import MOG2Detector
from skyeye.core.tracker import MultiObjectTracker
from skyeye.swifts.video_source import VideoFileSource


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python -m bench.export_detections <video> <out_dir>")
        raise SystemExit(2)
    video, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = MOG2Detector(min_area=8.0, max_detections=60)
    with VideoFileSource(video) as src:
        tracker = MultiObjectTracker(dt=1.0 / src.fps, max_distance=60, min_hits=3, max_age=10)
        with (out_dir / "detections.csv").open("w", newline="", encoding="utf-8") as df, \
             (out_dir / "ours_tracks.csv").open("w", newline="", encoding="utf-8") as tf:
            dw, tw = csv.writer(df), csv.writer(tf)
            dw.writerow(["frame_idx", "cx", "cy", "w", "h"])
            tw.writerow(["frame_idx", "track_id", "cx", "cy"])
            for fi, frame in enumerate(src.frames()):
                dets = detector.detect(frame)
                for d in dets:
                    cx, cy = d.centroid
                    dw.writerow([fi, cx, cy, d.bbox[2], d.bbox[3]])
                for t in tracker.update(dets):
                    tw.writerow([fi, t.id, t.cx, t.cy])
    print(f"wrote {out_dir/'detections.csv'} and {out_dir/'ours_tracks.csv'}")


if __name__ == "__main__":
    main()
