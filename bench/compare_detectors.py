"""Compare detectors on a clip: MOG2 (motion) vs YOLO (learned) — bench.

Runs both over the same frames and reports per-detector counts, YOLO's class
breakdown, and how much the two agree spatially (a YOLO box near a MOG2 blob).
On distant-swift footage the expectation is MOG2 >> YOLO (tiny silhouettes are
below YOLO's learned distribution); this quantifies it.

    python -m bench.compare_detectors <video> [max_frames]
"""

from __future__ import annotations

import sys
from collections import Counter

from bench.compare import compare
from skyeye.core.detector import MOG2Detector
from skyeye.core.yolo_detector import YoloDetector
from skyeye.swifts.video_source import VideoFileSource


def run(video, *, max_frames=None, yolo_conf=0.25, yolo_classes=None):
    mog = MOG2Detector(min_area=8.0, max_detections=60)
    yolo = YoloDetector(conf=yolo_conf, classes=yolo_classes)
    mog_pts, yolo_pts = [], []
    yolo_classes_seen: Counter = Counter()
    n_frames = 0
    with VideoFileSource(video) as src:
        for fi, frame in enumerate(src.frames()):
            if max_frames is not None and fi >= max_frames:
                break
            n_frames += 1
            for j, d in enumerate(mog.detect(frame)):
                cx, cy = d.centroid
                mog_pts.append((fi, j, cx, cy))
            for j, d in enumerate(yolo.detect(frame)):
                cx, cy = d.centroid
                yolo_pts.append((fi, j, cx, cy))
                yolo_classes_seen[d.class_name] += 1
    return mog_pts, yolo_pts, yolo_classes_seen, n_frames


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m bench.compare_detectors <video> [max_frames]")
        raise SystemExit(2)
    max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else None
    mog_pts, yolo_pts, classes, n = run(sys.argv[1], max_frames=max_frames)

    print(f"frames={n}")
    print(f"MOG2 detections: {len(mog_pts)}  ({len(mog_pts)/max(n,1):.1f}/frame)")
    print(f"YOLO detections: {len(yolo_pts)}  ({len(yolo_pts)/max(n,1):.1f}/frame)")
    print(f"YOLO classes: {dict(classes.most_common())}")
    m = compare(yolo_pts, mog_pts, max_match_dist=30.0)
    print(f"YOLO dets near a MOG2 blob: {m['match_frac_a']*100:.0f}% "
          f"(mean dist {m['mean_match_dist_px']} px)" if m["matched"]
          else "YOLO dets near a MOG2 blob: none matched")


if __name__ == "__main__":
    main()
