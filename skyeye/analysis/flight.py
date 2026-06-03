"""Swift flight analysis (change-order v2, analysis layer).

Turns track telemetry (one row per track per frame, image plane) into flight
metrics — per track (speed, turn rate, path) and per frame for the flock
(density, mean speed, spatial spread). Pairs with call activity in
``swifts.audiovisual`` to study the screaming-party coupling.

Metrics are in pixel units (px, px/s, deg/s): the image plane has no metric
scale without camera calibration / range. They are directly comparable across
clips shot at the same zoom, and the ratios/correlations are scale-free.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class TrackFlight:
    """Flight summary for one track."""

    track_id: int
    n_frames: int
    duration_s: float
    mean_speed_px_s: float
    max_speed_px_s: float
    mean_abs_turn_rate_dps: float
    path_length_px: float


@dataclass
class FlockSeries:
    """Per-frame flock metrics on the video time grid."""

    t_ms: np.ndarray
    n_tracks: np.ndarray            # objects tracked per frame
    mean_speed_px_s: np.ndarray     # mean track speed that frame
    spread_px: np.ndarray           # RMS spread of track centroids about their mean


def _by_track(rows: list[dict]) -> dict[int, list[dict]]:
    groups: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("track_id") is not None:
            groups[r["track_id"]].append(r)
    for g in groups.values():
        g.sort(key=lambda r: r["t_ms"])
    return groups


def per_track_flight(rows: list[dict], fps: float = 30.0, *, min_frames: int = 5
                     ) -> list[TrackFlight]:
    """Per-track flight metrics, computed from the centroid path.

    Tracks shorter than ``min_frames`` are dropped (too brief to characterise).
    Speed/turn rate come from the position series, not the per-frame velocity
    field, so they are robust to a single noisy step.
    """
    out: list[TrackFlight] = []
    for tid, g in _by_track(rows).items():
        if len(g) < min_frames:
            continue
        cx = np.array([r["cx"] for r in g], float)
        cy = np.array([r["cy"] for r in g], float)
        dt = 1.0 / fps

        dx, dy = np.diff(cx), np.diff(cy)
        step = np.hypot(dx, dy)
        speed = step / dt                       # px/s per step
        heading = np.unwrap(np.arctan2(dy, dx))
        turn_rate = np.degrees(np.diff(heading)) / dt if len(heading) > 1 else np.array([0.0])

        out.append(TrackFlight(
            track_id=tid,
            n_frames=len(g),
            duration_s=(g[-1]["t_ms"] - g[0]["t_ms"]) / 1000.0,
            mean_speed_px_s=float(speed.mean()),
            max_speed_px_s=float(speed.max()),
            mean_abs_turn_rate_dps=float(np.abs(turn_rate).mean()),
            path_length_px=float(step.sum()),
        ))
    return out


def flock_series(rows: list[dict], fps: float = 30.0) -> FlockSeries:
    """Per-frame flock metrics: count, mean speed, spatial spread."""
    by_t: dict[float, list[dict]] = defaultdict(list)
    for r in rows:
        by_t[r["t_ms"]].append(r)
    times = np.array(sorted(by_t))

    n_tracks, mean_speed, spread = [], [], []
    for t in times:
        present = [r for r in by_t[t] if r.get("track_id") is not None]
        n_tracks.append(by_t[t][0]["n_tracks"] if by_t[t] else 0)
        speeds = [np.hypot(r["vx"] or 0.0, r["vy"] or 0.0) * fps for r in present]
        mean_speed.append(float(np.mean(speeds)) if speeds else 0.0)
        if len(present) >= 2:
            xs = np.array([r["cx"] for r in present])
            ys = np.array([r["cy"] for r in present])
            spread.append(float(np.sqrt(xs.var() + ys.var())))
        else:
            spread.append(0.0)

    return FlockSeries(t_ms=times, n_tracks=np.array(n_tracks),
                       mean_speed_px_s=np.array(mean_speed), spread_px=np.array(spread))


def summary(rows: list[dict], fps: float = 30.0, *, min_frames: int = 5) -> dict:
    """One-line-ish flock summary over a clip (for reports/CLI)."""
    tracks = per_track_flight(rows, fps, min_frames=min_frames)
    flock = flock_series(rows, fps)
    return {
        "n_tracks_total": len(tracks),
        "mean_track_duration_s": float(np.mean([t.duration_s for t in tracks])) if tracks else 0.0,
        "mean_speed_px_s": float(np.mean([t.mean_speed_px_s for t in tracks])) if tracks else 0.0,
        "mean_abs_turn_rate_dps": (
            float(np.mean([t.mean_abs_turn_rate_dps for t in tracks])) if tracks else 0.0),
        "peak_concurrent_tracks": int(flock.n_tracks.max()) if flock.n_tracks.size else 0,
    }
