"""Branch B detect+track pipeline over a frame source (change-order v2).

Shared by the CLI entry point (``main_swifts``) and the audiovisual fusion
(``audiovisual.analyze_clip``): run the core detector + tracker over any
``Source`` and log one base-schema telemetry row per track per frame.
"""

from __future__ import annotations

from pathlib import Path

from skyeye.core.detector import MOG2Detector
from skyeye.core.telemetry import TelemetryWriter, TrackRecord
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
