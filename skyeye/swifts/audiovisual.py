"""Audiovisual fusion of a swift screaming-party (change-order v2, C8).

The original contribution (change-order section 9.4): from one clip, line up the
*flight dynamics* of the flock (multi-object tracking) with the *calling* of the
same group (4-9 kHz activity), on a common ``t_ms`` axis, and measure whether
vocal activity and flight dynamics move together. No off-the-shelf tool does
this synchronous, single-clip flight+call coupling.

Track telemetry (video frame rate) and call activity (spectrogram frame rate)
live on different grids, so the audio line is resampled onto the video frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skyeye.swifts.calls import CallActivity


@dataclass
class FusedSeries:
    """Flight + call series on the shared video-frame time axis."""

    t_ms: np.ndarray
    n_tracks: np.ndarray        # objects tracked per frame
    mean_speed: np.ndarray      # mean track speed (px/s)
    band_energy: np.ndarray     # 4-9 kHz energy, resampled onto t_ms
    call_event: np.ndarray      # 1 while a call is active, resampled onto t_ms


def fuse(track_rows: list[dict], activity: CallActivity, *, fps: float = 30.0) -> FusedSeries:
    """Align per-frame track metrics with call activity on the video time grid."""
    by_t: dict[float, list[dict]] = {}
    for r in track_rows:
        by_t.setdefault(r["t_ms"], []).append(r)
    times = np.array(sorted(by_t))

    n_tracks, mean_speed = [], []
    for t in times:
        rows = by_t[t]
        speeds = [np.hypot(r["vx"] or 0.0, r["vy"] or 0.0)
                  for r in rows if r["track_id"] is not None]
        n_tracks.append(rows[0]["n_tracks"] if rows else 0)
        mean_speed.append(float(np.mean(speeds)) if speeds else 0.0)

    # per-frame velocity is px/frame; report px/s
    mean_speed = np.array(mean_speed) * fps

    if activity.t_ms.size:
        band = np.interp(times, activity.t_ms, activity.energy, left=0.0, right=0.0)
        call = (np.interp(times, activity.t_ms, activity.call_event.astype(float),
                          left=0.0, right=0.0) >= 0.5).astype(int)
    else:
        band = np.zeros_like(times)
        call = np.zeros_like(times, dtype=int)

    return FusedSeries(t_ms=times, n_tracks=np.array(n_tracks), mean_speed=mean_speed,
                       band_energy=band, call_event=call)


def activity_flight_correlation(fused: FusedSeries, *, metric: str = "mean_speed") -> float:
    """Pearson correlation between call-band energy and a flight metric.

    Positive => the flock calls more when it flies faster / there are more birds
    (the screaming-party coupling). Returns 0.0 if either series is constant.
    """
    a = fused.band_energy
    b = getattr(fused, metric)
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def analyze_clip(video_path: str | Path, *, work_dir: str | Path | None = None,
                 detector=None, tracker=None):
    """End-to-end: clip -> tracks + calls -> fused series + correlation.

    Returns ``(FusedSeries, correlation)``. Writes intermediate tracks CSV and
    extracted WAV next to the clip (or in ``work_dir``). Pass tuned ``detector``
    / ``tracker`` for real footage (e.g. ``MOG2Detector(max_detections=...)``).
    """
    from skyeye.core.telemetry import read_run
    from skyeye.swifts.audio import extract_audio, load_wav
    from skyeye.swifts.calls import detect_calls
    from skyeye.swifts.pipeline import run_swifts
    from skyeye.swifts.video_source import VideoFileSource

    video_path = Path(video_path)
    work = Path(work_dir) if work_dir else video_path.parent
    tracks_csv = work / f"{video_path.stem}_tracks.csv"
    wav = work / f"{video_path.stem}_audio.wav"

    with VideoFileSource(video_path) as src:
        fps = src.fps
        run_swifts(src, tracks_csv, detector=detector, tracker=tracker)
    extract_audio(video_path, wav)
    samples, sr = load_wav(wav)
    activity = detect_calls(samples, sr)
    fused = fuse(read_run(tracks_csv), activity, fps=fps)
    return fused, activity_flight_correlation(fused)
