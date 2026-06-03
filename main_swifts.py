"""Branch B entry point — offline swift video analysis (change-order v2, C6).

Runs the shared core over a recorded clip:

    VideoFileSource -> MOG2Detector -> MultiObjectTracker -> telemetry

Each tracked object is logged per frame in the base telemetry schema. Audio
analysis (C7) and the audiovisual fusion (C8) build on top of these tracks.

    python main_swifts.py <video> [out.csv]
"""

from __future__ import annotations

import sys

from skyeye.core.telemetry import read_run
from skyeye.swifts.pipeline import run_swifts
from skyeye.swifts.video_source import VideoFileSource


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python main_swifts.py <video> [out.csv]")
        raise SystemExit(2)

    video = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "runs/swifts.csv"
    with VideoFileSource(video) as src:
        run_swifts(src, out)
    rows = read_run(out)
    ids = {r["track_id"] for r in rows if r["track_id"] is not None}
    print(f"wrote {out} : {len(rows)} rows, {len(ids)} distinct tracks")


if __name__ == "__main__":
    main()
