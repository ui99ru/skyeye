"""Branch B entry point — offline swift video analysis (change-order v2, C6).

Runs the shared core over a recorded clip:

    VideoFileSource -> MOG2Detector -> MultiObjectTracker -> telemetry

Each tracked object is logged per frame in the base telemetry schema. Audio
analysis (C7) and the audiovisual fusion (C8) build on top of these tracks.

    python main_swifts.py <video> [out.csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

from skyeye.core.detector import MOG2Detector
from skyeye.core.telemetry import TelemetryWriter, TrackRecord, read_run
from skyeye.core.tracker import MultiObjectTracker


def run_swifts(source, out_path: str | Path, *, detector=None, tracker=None) -> Path:
    """Detect + track over a frame source, logging tracks to ``out_path``."""
    detector = detector or MOG2Detector()
    tracker = tracker or MultiObjectTracker()
    out_path = Path(out_path)

    with TelemetryWriter(out_path) as log:
        for fi, frame in enumerate(source.frames()):
            tracks = tracker.update(detector.detect(frame))
            n = len(tracks)
            if not tracks:
                log.write(TrackRecord(frame_idx=fi, t_ms=frame.timestamp_ms, n_tracks=0))
                continue
            for t in tracks:
                log.write(TrackRecord(
                    frame_idx=fi, t_ms=frame.timestamp_ms, track_id=t.id,
                    cx=t.cx, cy=t.cy, vx=t.vx, vy=t.vy,
                    area=t.bbox[2] * t.bbox[3], confidence=1.0, n_tracks=n,
                ))
    return out_path


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python main_swifts.py <video> [out.csv]")
        raise SystemExit(2)
    from skyeye.swifts.video_source import VideoFileSource

    video = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "runs/swifts.csv"
    with VideoFileSource(video) as src:
        run_swifts(src, out)
    rows = read_run(out)
    ids = {r["track_id"] for r in rows if r["track_id"] is not None}
    print(f"wrote {out} : {len(rows)} rows, {len(ids)} distinct tracks")


if __name__ == "__main__":
    main()
