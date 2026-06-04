#!/usr/bin/env python3
"""Export our detector+tracker output over a video to a compact JSON (branch B/C).

Runs the *real* ``MOG2Detector`` + ``MultiObjectTracker`` over a clip and writes
``<name>.tracks.json`` — per-frame boxes + stable IDs — for the Swift Shooter game's
"detection mode" to replay. The game then lets you shoot the swifts our system
actually found (boxes/IDs come straight from here), closing the loop
detection (B) -> target -> spread/hit (C).

    python scripts/export_tracks.py runs/swifts.mp4 --out docs/swift_shooter/clips/swifts.tracks.json

The clip the browser plays must be H.264 (``ffmpeg`` transcode) and the tracks must
be exported from *that* file so frame indices line up.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from skyeye.core.detector import MOG2Detector
from skyeye.core.tracker import MultiObjectTracker
from skyeye.swifts.video_source import VideoFileSource


def export_tracks(video: str | Path, out_json: str | Path) -> dict:
    det, trk = MOG2Detector(), MultiObjectTracker()
    frames: list[list[dict]] = []
    width = height = 0
    fps = 30.0
    with VideoFileSource(video) as s:
        fps = s.fps
        for f in s.frames():
            width, height = f.width, f.height
            tracks = trk.update(det.detect(f))
            frames.append([
                {"id": int(t.id), "x": round(t.bbox[0], 1), "y": round(t.bbox[1], 1),
                 "w": round(t.bbox[2], 1), "h": round(t.bbox[3], 1)}
                for t in tracks
            ])
    data = {"fps": fps, "width": width, "height": height,
            "n_frames": len(frames), "frames": frames}
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data), encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="output tracks JSON path")
    args = ap.parse_args()
    data = export_tracks(args.video, args.out)
    print(f"wrote {args.out}: {data['n_frames']} frames, "
          f"{data['width']}x{data['height']} @ {data['fps']:.0f}fps")


if __name__ == "__main__":
    main()
