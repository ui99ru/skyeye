"""Audiovisual fusion — flight + calls on one time axis (change-order v2, C8)."""

import subprocess

import cv2
import numpy as np

from skyeye.swifts.audiovisual import activity_flight_correlation, analyze_clip, fuse
from skyeye.swifts.calls import CallActivity

FPS = 30.0


def _track_rows(speed_per_frame):
    n = len(speed_per_frame)
    t_ms = np.arange(n) * 1000.0 / FPS
    return [{"t_ms": t_ms[k], "track_id": 0, "vx": float(speed_per_frame[k]), "vy": 0.0,
             "n_tracks": 1} for k in range(n)], t_ms


def test_fuse_aligns_grids():
    speed = np.full(20, 2.0)
    rows, t_ms = _track_rows(speed)
    act = CallActivity(t_ms=t_ms.copy(), energy=np.ones(20), call_event=np.ones(20, int),
                       onsets_ms=np.array([0.0]))
    fused = fuse(rows, act, fps=FPS)
    assert len(fused.t_ms) == 20
    assert np.allclose(fused.mean_speed, 2.0 * FPS)   # px/frame -> px/s
    assert fused.call_event.max() == 1


def test_positive_coupling_detected():
    # calling energy tracks flight speed -> strong positive correlation
    speed = 1.0 + 0.8 * np.sin(2 * np.pi * np.arange(60) / 60)
    rows, t_ms = _track_rows(speed)
    act = CallActivity(t_ms=t_ms.copy(), energy=speed.copy(),
                       call_event=(speed > 1.0).astype(int), onsets_ms=np.array([]))
    fused = fuse(rows, act, fps=FPS)
    assert activity_flight_correlation(fused) > 0.8


def test_constant_energy_zero_correlation():
    speed = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(40) / 40)
    rows, t_ms = _track_rows(speed)
    act = CallActivity(t_ms=t_ms.copy(), energy=np.ones(40),  # flat -> no correlation
                       call_event=np.ones(40, int), onsets_ms=np.array([0.0]))
    fused = fuse(rows, act, fps=FPS)
    assert activity_flight_correlation(fused) == 0.0


def test_analyze_clip_end_to_end(tmp_path):
    import imageio_ffmpeg

    # 1) moving-blob video (no audio)
    h, w, n = 240, 320, 40
    blob = tmp_path / "blob.avi"
    writer = cv2.VideoWriter(str(blob), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (w, h))
    for k in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        cx = 30 + 6 * k
        cv2.rectangle(img, (cx - 12, 108), (cx + 12, 132), (255, 255, 255), -1)
        writer.write(img)
    writer.release()

    # 2) mux a 6 kHz tone onto it (PCM audio in AVI)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    clip = tmp_path / "clip.avi"
    subprocess.run([
        ffmpeg, "-y", "-i", str(blob),
        "-f", "lavfi", "-i", "sine=frequency=6000:duration=2",
        "-shortest", "-c:v", "copy", "-c:a", "pcm_s16le", str(clip),
    ], check=True, capture_output=True)

    fused, corr = analyze_clip(clip, work_dir=tmp_path)
    assert len(fused.t_ms) > 0
    assert fused.n_tracks.max() >= 1          # the blob is tracked
    # continuous tone -> no transient "call", but band energy is present
    assert fused.band_energy.max() > 0.0
    assert isinstance(corr, float)
