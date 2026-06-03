"""Branch B visualisation (change-order v2)."""

import cv2
import numpy as np

from skyeye.swifts.video_source import VideoFileSource
from skyeye.swifts.visualize import annotate_video, save_spectrogram

H, W = 240, 320


def _write_blob_avi(path, n=30):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (W, H))
    for k in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        cx = 30 + 6 * k
        cv2.rectangle(img, (cx - 12, 108), (cx + 12, 132), (255, 255, 255), -1)
        writer.write(img)
    writer.release()


def test_annotate_video_writes_readable_output(tmp_path):
    src = tmp_path / "blob.avi"
    _write_blob_avi(src, n=30)
    out = annotate_video(src, tmp_path / "annot.mp4")
    assert out.exists()
    with VideoFileSource(out) as v:
        frames = list(v.frames())
    assert len(frames) == 30
    assert frames[0].width == W and frames[0].height == H


def test_save_spectrogram_writes_image(tmp_path):
    sr = 22050
    t = np.arange(sr) / sr
    x = 0.5 * np.sin(2 * np.pi * 6000 * t)
    out = save_spectrogram(x, sr, tmp_path / "spec.png")
    assert out.exists()
    img = cv2.imread(str(out))
    assert img is not None and img.shape[0] > 0 and img.shape[1] > 0
