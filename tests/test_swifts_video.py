"""Branch B video sources + detect/track pipeline (change-order v2, C6)."""

import cv2
import numpy as np

from skyeye.core.interfaces import Source
from skyeye.core.telemetry import read_run
from skyeye.swifts.pipeline import run_swifts
from skyeye.swifts.video_source import FramesSource, VideoFileSource

H, W = 240, 320


def _moving_blob_frames(n=40, s=24, x0=30, dx=6, y=120):
    frames = []
    for k in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        cx = x0 + dx * k
        cv2.rectangle(img, (cx - s // 2, y - s // 2), (cx + s // 2, y + s // 2),
                      (255, 255, 255), -1)
        frames.append(img)
    return frames


def test_frames_source_protocol_and_timestamps():
    src = FramesSource(_moving_blob_frames(5), fps=50.0)
    assert isinstance(src, Source)
    frames = list(src.frames())
    assert len(frames) == 5
    assert frames[0].timestamp_ms == 0.0
    assert frames[1].timestamp_ms == 20.0  # 1000/50
    assert frames[0].width == W and frames[0].height == H


def test_video_file_source_roundtrip(tmp_path):
    path = tmp_path / "clip.avi"
    frames = _moving_blob_frames(30)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (W, H))
    assert writer.isOpened()
    for img in frames:
        writer.write(img)
    writer.release()

    with VideoFileSource(path) as src:
        read = list(src.frames())
    assert len(read) == 30
    assert read[0].width == W and read[0].height == H


def test_pipeline_tracks_a_moving_blob(tmp_path):
    out = tmp_path / "swifts.csv"
    src = FramesSource(_moving_blob_frames(40), fps=30.0)
    run_swifts(src, out)
    rows = read_run(out)
    assert len(rows) >= 40  # at least one row per frame
    ids = {r["track_id"] for r in rows if r["track_id"] is not None}
    assert len(ids) >= 1  # the moving blob is tracked
