"""Intercept cinematic — drone approaches, turret fires a burst, drone goes down.

A schematic 2-D render (sky + sized silhouette, the same style as
``render_clip``), but staged as an *engagement*: a fixed-wing drone flies in at the
position, the co-located turret tracks it and fires paintballs at a marker's
cadence, and the drone is downed when a ball connects. It then falls ballistically
with a tumble and a paint splat.

Honesty: every ball's hit/miss is drawn from the **real error model** — a 2-D
Gaussian miss of sigma = RSS of the §7 budget at that range, scored against the
target's effective radius (this *is* ``error_budget.p_hit`` in expectation). The
kill is not scripted; it emerges from the burst (many balls, each with the true
per-shot chance). With a rangefinder the per-shot chance is modest but a sustained
burst downs the target; turn the rangefinder off and the same burst usually whiffs
— the bottleneck, shown as a story rather than a number.

Not photoreal, not a claim a real turret works — a grounded visualization of the
modelled physics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, sin
from pathlib import Path

import cv2
import numpy as np

from skyeye.core.geometry import CameraModel, world_to_angles, world_to_pixel
from skyeye.firing.ballistics import BallisticsParams
from skyeye.firing.error_budget import build_error_sources, p_hit, rss
from skyeye.params import load_params
from skyeye.simulation.render_clip import _draw_drone, _sky_background


@dataclass
class InterceptResult:
    out_path: Path
    frames: int
    shots: int
    hit: bool
    hit_shot: int | None
    range_at_hit_m: float | None
    per_shot_p_hit: float       # representative single-shot P(hit) near the kill range
    with_rangefinder: bool
    note: str
    shot_log: list = field(default_factory=list)


def _approach_path(fps, *, v_mps, start, end, alt_m, post_s):
    """World-ENU positions for a drone flying in along start->end (+overshoot)."""
    dt = 1.0 / fps
    a = np.array([start[0], start[1], alt_m], float)
    b = np.array([end[0], end[1], alt_m], float)
    horiz = b[:2] - a[:2]
    dist = float(np.linalg.norm(horiz))
    direction = horiz / dist
    n_in = int(dist / (v_mps * dt))
    pts = [np.array([a[0] + direction[0] * v_mps * dt * i,
                     a[1] + direction[1] * v_mps * dt * i, alt_m]) for i in range(n_in)]
    # overshoot: keep flying straight past closest approach for post_s
    last = pts[-1].copy() if pts else a
    for _ in range(int(post_s * fps)):
        last = last + np.array([direction[0] * v_mps * dt, direction[1] * v_mps * dt, 0.0])
        pts.append(last.copy())
    return pts, np.array([direction[0] * v_mps, direction[1] * v_mps, 0.0])


def _draw_drone_rot(img, px, py, span_px, angle_rad):
    """Drone silhouette rotated by ``angle_rad`` (for the tumble after a hit)."""
    span = max(span_px, 4.0)
    c, s = cos(angle_rad), sin(angle_rad)
    half = span / 2.0
    p1 = (int(px - half * c), int(py - half * s))
    p2 = (int(px + half * c), int(py + half * s))
    cv2.line(img, p1, p2, (55, 50, 48), max(int(span * 0.10), 2), cv2.LINE_AA)


def _text(img, s, x, y, colour=(255, 255, 255)):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1, cv2.LINE_AA)


def render_intercept(
    out_path: str | Path = "runs/intercept.mp4",
    *,
    wingspan_m: float = 1.2,
    hfov_deg: float = 66.0,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    v_mps: float = 18.0,
    alt_m: float = 16.0,
    start_ne: tuple[float, float] = (6.0, 60.0),
    end_ne: tuple[float, float] = (-5.0, 6.0),
    post_s: float = 1.2,
    with_rangefinder: bool = True,
    fire_period_frames: int = 2,
    max_range_m: float = 50.0,
    params=None,
    seed: int = 0,
) -> InterceptResult:
    """Render the engagement to ``out_path``; return an :class:`InterceptResult`."""
    params = params or load_params()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cam = CameraModel.from_fov(width, height, hfov_deg)
    bp = BallisticsParams.from_params(params)
    r_eff = float(params.value("target_eff_size_factor")) * wingspan_m
    g = bp.gravity_mps2
    rng = np.random.default_rng(seed)

    path, vel = _approach_path(fps, v_mps=v_mps, start=start_ne, end=end_ne,
                               alt_m=alt_m, post_s=post_s)
    # The turret tracks the drone: the camera points at it (smoothed, slight lag),
    # so it stays framed through the whole approach. Angles freeze on the kill, so
    # the downed drone falls out of frame.
    pan_s, tilt_s, _ = world_to_angles(path[0])
    gun_px = (width // 2, height - 1)
    dt = 1.0 / fps

    bg = _sky_background(width, height, seed)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))

    killed = False
    dead_pos = None
    dead_vel = None
    tumble = 0.0
    splats: list[tuple[int, int, int]] = []   # (px, py, age)
    active_tracers: list[dict] = []
    shots = 0
    hit_shot = None
    range_at_hit = None
    shot_log = []
    p_near_kill = 0.0

    for k, pos in enumerate(path):
        frame = bg + rng.normal(0.0, 3.0, bg.shape).astype(np.float32)
        img = np.clip(frame, 0, 255).astype(np.uint8)

        if not killed:
            pan_t, tilt_t, depth = world_to_angles(pos)
            pan_s += 0.5 * (pan_t - pan_s)      # track the drone (first-order servo)
            tilt_s += 0.5 * (tilt_t - tilt_s)
            try:
                px, py = world_to_pixel(pos, pan_s, tilt_s, cam)
            except ValueError:
                writer.write(img)
                continue
            span_px = cam.fx * wingspan_m / depth
            in_frame = 0 <= px <= width and 0 <= py <= height

            # marker cadence: fire while the target is in frame and within range
            if in_frame and depth <= max_range_m and k % fire_period_frames == 0:
                sigma = rss(build_error_sources(depth, bp, params=params,
                                                with_rangefinder=with_rangefinder))
                miss = rng.normal(0.0, sigma, size=2)        # metres, across the bore
                hit = float(np.hypot(*miss)) <= r_eff
                shots += 1
                p_shot = p_hit(sigma, r_eff)
                shot_log.append({"frame": k, "range_m": round(depth, 1),
                                 "p_hit": round(p_shot, 3), "hit": hit})
                impact_px = (int(px + miss[0] * cam.fx / depth),
                             int(py + miss[1] * cam.fx / depth))
                active_tracers.append({"impact": impact_px, "born": k, "hit": hit})
                if hit and not killed:
                    killed = True
                    hit_shot = shots
                    range_at_hit = round(depth, 1)
                    p_near_kill = p_shot
                    dead_pos = pos.copy()
                    dead_vel = vel.astype(float).copy()
                    splats.append((int(px), int(py), 0))

            _draw_drone(img, px, py, span_px)

        else:  # downed: ballistic fall + tumble
            dead_vel[2] -= g * dt
            dead_vel[:2] *= 0.97
            dead_pos = dead_pos + dead_vel * dt
            tumble += 6.0 * dt
            try:
                px, py = world_to_pixel(dead_pos, pan_s, tilt_s, cam)  # frozen angles
                depth = float(np.linalg.norm(dead_pos))
                span_px = cam.fx * wingspan_m / depth
                if 0 <= px <= width and 0 <= py <= height:
                    _draw_drone_rot(img, px, py, span_px, tumble)
            except ValueError:
                pass

        # tracers (paint balls flying out), then fade
        for tr in active_tracers:
            age = k - tr["born"]
            frac = min(age / 3.0, 1.0)
            tip = (int(gun_px[0] + (tr["impact"][0] - gun_px[0]) * frac),
                   int(gun_px[1] + (tr["impact"][1] - gun_px[1]) * frac))
            cv2.circle(img, tip, 3, (60, 220, 255), -1, cv2.LINE_AA)
            if frac >= 1.0 and tr["hit"]:
                splats.append((tr["impact"][0], tr["impact"][1], 0))
        active_tracers = [t for t in active_tracers if k - t["born"] <= 4]

        # paint splats (persist)
        for i, (sx, sy, sage) in enumerate(splats):
            cv2.circle(img, (sx, sy), 6 + sage // 2, (60, 120, 255), -1, cv2.LINE_AA)
            splats[i] = (sx, sy, sage + 1)

        # HUD
        status = "DOWN" if killed else "TRACK/FIRE"
        rf = "rangefinder ON" if with_rangefinder else "size-only (no rangefinder)"
        _text(img, f"{rf}   shots {shots}   {status}", 12, 26)
        if not killed:
            _text(img, f"range ~{float(np.linalg.norm(pos)):4.0f} m", 12, 52)
        else:
            _text(img, f"HIT at shot {hit_shot}, range {range_at_hit} m", 12, 52,
                  colour=(0, 220, 0))
        writer.write(img)

    writer.release()

    # Honest full-burst statistic: how many balls *would* fire over the whole
    # in-range window, and the cumulative chance at the median in-range range —
    # independent of where this particular sampled kill happened to land.
    depths = [float(np.linalg.norm(p)) for p in path]
    in_range = [d for d in depths if d <= max_range_m]
    n_window = max(len(in_range) // fire_period_frames, 1)
    p_med = p_hit(rss(build_error_sources(float(np.median(in_range)), bp, params=params,
                                          with_rangefinder=with_rangefinder)), r_eff) \
        if in_range else 0.0
    cum_full = 1.0 - (1.0 - p_med) ** n_window
    rf = "rangefinder" if with_rangefinder else "size-only (no rangefinder)"
    note = (
        f"Burst of ~{n_window} balls over the approach; per-shot P(hit)~{p_med:.0%} "
        f"({rf} regime) -> cumulative ~{cum_full:.0%} of downing it over the pass. "
        f"The kill is a sampled outcome of the real error model, not scripted."
    )
    return InterceptResult(out_path=out_path, frames=len(path), shots=shots,
                           hit=killed, hit_shot=hit_shot, range_at_hit_m=range_at_hit,
                           per_shot_p_hit=round(p_near_kill, 3),
                           with_rangefinder=with_rangefinder, note=note, shot_log=shot_log)


if __name__ == "__main__":
    r = render_intercept()
    print(f"wrote {r.out_path}: {r.frames} frames, {r.shots} shots, "
          f"hit={r.hit} (shot {r.hit_shot}, range {r.range_at_hit_m} m)")
    print(r.note)
