"""Compare SkyEye tracking against TRex on one clip (change-order v2, section 9.1).

Runs SkyEye's detector+tracker over the clip, loads TRex's exported tracks for
the same clip, and prints mutual-agreement metrics (bench.compare). This is a
system-level comparison: TRex uses its own background-subtraction detector, so
both detector and tracker differ — the metrics ask whether the two systems see
the same objects in the same places.

    python -m bench.run_trex_comparison <video> <trex_data_dir>
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from bench.adapters.trex import load_trex_tracks
from bench.compare import compare, load_skyeye_tracks
from skyeye.core.detector import MOG2Detector
from skyeye.core.tracker import MultiObjectTracker
from skyeye.swifts.pipeline import run_swifts
from skyeye.swifts.video_source import VideoFileSource


def run(video: str | Path, trex_data_dir: str | Path, *, max_match_dist: float = 30.0) -> dict:
    video = Path(video)
    with VideoFileSource(video) as src:
        fps = src.fps
        detector = MOG2Detector(min_area=8.0, max_detections=60)
        tracker = MultiObjectTracker(dt=1.0 / fps, max_distance=60, min_hits=3, max_age=10)
        tmp = Path(tempfile.gettempdir()) / f"skyeye_{video.stem}.csv"
        run_swifts(src, tmp, detector=detector, tracker=tracker)

    ours = load_skyeye_tracks(tmp)
    trex = load_trex_tracks(trex_data_dir, video.stem)
    metrics = compare(ours, trex, max_match_dist=max_match_dist)
    return metrics


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python -m bench.run_trex_comparison <video> <trex_data_dir>")
        raise SystemExit(2)
    m = run(sys.argv[1], sys.argv[2])
    print("SkyEye vs TRex (mutual agreement):")
    for k, v in m.items():
        print(f"  {k:18s} {v}")


if __name__ == "__main__":
    main()
