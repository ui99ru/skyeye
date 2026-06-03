"""Overlay a track CSV onto a video (bench visualisation).

Draws a marker + id for every track point of any ``frame_idx,track_id,cx,cy``
CSV over the source video — works for SkyEye's tracks, Norfair's, or any
adapter's output, so two trackers can be compared frame by frame by eye.
Norfair itself outputs tracks, not video; this renders them.

    python -m bench.annotate_tracks <video> <tracks.csv> <out.mp4> [label]
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2

from skyeye.swifts.video_source import VideoFileSource


def annotate_tracks(video: str | Path, tracks_csv: str | Path, out_path: str | Path,
                    *, label: str = "tracks") -> Path:
    by_frame: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    with Path(tracks_csv).open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            by_frame[int(r["frame_idx"])].append(
                (int(r["track_id"]), float(r["cx"]), float(r["cy"])))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with VideoFileSource(video) as src:
        for fi, frame in enumerate(src.frames()):
            img = frame.image
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         src.fps, (frame.width, frame.height))
            pts = by_frame.get(fi, [])
            for tid, cx, cy in pts:
                c = (int(cx), int(cy))
                cv2.circle(img, c, 10, (0, 255, 0), 2)
                cv2.putText(img, str(tid), (c[0] + 8, c[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(img, f"{label}: {len(pts)}", (20, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 2)
            writer.write(img)
    if writer is not None:
        writer.release()
    return out_path


def main() -> None:
    if len(sys.argv) < 4:
        print("usage: python -m bench.annotate_tracks <video> <tracks.csv> <out.mp4> [label]")
        raise SystemExit(2)
    label = sys.argv[4] if len(sys.argv) > 4 else "tracks"
    out = annotate_tracks(sys.argv[1], sys.argv[2], sys.argv[3], label=label)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
