"""Track overlay onto video (bench/annotate_tracks)."""

import cv2
import numpy as np

from bench.annotate_tracks import annotate_tracks
from skyeye.swifts.video_source import VideoFileSource

H, W, N = 240, 320, 20


def test_annotate_tracks_writes_readable_video(tmp_path):
    src = tmp_path / "blob.avi"
    writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (W, H))
    for _ in range(N):
        writer.write(np.zeros((H, W, 3), np.uint8))
    writer.release()

    tracks = tmp_path / "tracks.csv"
    lines = ["frame_idx,track_id,cx,cy"]
    for k in range(N):
        lines.append(f"{k},0,{30 + 5 * k},120")
    tracks.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = annotate_tracks(src, tracks, tmp_path / "annot.mp4", label="t")
    assert out.exists()
    with VideoFileSource(out) as v:
        frames = list(v.frames())
    assert len(frames) == N
    assert frames[0].width == W and frames[0].height == H
