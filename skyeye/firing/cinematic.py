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
from math import atan2, cos, sin
from pathlib import Path

import cv2
import numpy as np

from skyeye.core.geometry import CameraModel, world_to_angles, world_to_pixel
from skyeye.firing.ballistics import BallisticsParams
from skyeye.firing.error_budget import build_error_sources, p_hit, rss
from skyeye.params import load_params
from skyeye.simulation.render_clip import _sky_background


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


def _draw_plane(img, px, py, span_px, heading_rad, colour=(55, 50, 48)):
    """A small fixed-wing top-view glyph: fuselage + swept wings + tailplane.

    ``heading_rad`` is the nose direction in screen coords, so the plane points
    along its travel (and spins when ``heading_rad`` includes the tumble).
    """
    span = max(span_px, 7.0)
    along = np.array([cos(heading_rad), sin(heading_rad)])
    perp = np.array([-along[1], along[0]])
    p = np.array([float(px), float(py)])
    th = max(int(span * 0.07), 2)

    def _ln(a, b, t):
        cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), colour, t, cv2.LINE_AA)

    _ln(p - along * span * 0.45, p + along * span * 0.55, th)               # fuselage
    wc = p - along * span * 0.05                                            # wing root
    _ln(wc + perp * span * 0.5 - along * span * 0.12,
        wc - perp * span * 0.5 - along * span * 0.12, th)                   # swept wing
    tc = p - along * span * 0.40                                            # tail
    _ln(tc + perp * span * 0.22, tc - perp * span * 0.22, max(th - 1, 1))   # tailplane


def _draw_reticle(img, px, py, size, colour=(0, 230, 0)):
    """Corner-bracket tracking box + centre cross (the 'camera locked on' cue)."""
    h = int(max(size, 16))
    x, y = int(px), int(py)
    g = max(h // 3, 5)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = x + sx * h, y + sy * h
            cv2.line(img, (cx, cy), (cx - sx * g, cy), colour, 2, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy - sy * g), colour, 2, cv2.LINE_AA)
    cv2.drawMarker(img, (x, y), colour, cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)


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

    pan0, tilt0 = pan_s, tilt_s
    bg = _sky_background(width, height, seed)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))

    killed = False
    dead_pos = dead_vel = None
    tumble = 0.0
    heading = 0.0
    trail: list[tuple[int, int]] = []
    active_tracers: list[dict] = []
    shots = 0
    hit_shot = None
    range_at_hit = None
    shot_log = []
    p_near_kill = 0.0

    def _screen_heading(world_pos, world_vel, pan, tilt):
        """Nose direction in screen coords from the world velocity (stable)."""
        try:
            ax, ay = world_to_pixel(world_pos, pan, tilt, cam)
            bx, by = world_to_pixel(world_pos + world_vel * dt, pan, tilt, cam)
        except ValueError:
            return None
        return atan2(by - ay, bx - ax) if (abs(bx - ax) + abs(by - ay)) > 1e-6 else None

    for k, pos in enumerate(path):
        # the sky slides opposite the camera pan/tilt -> reads as the turret panning
        mat = np.array([[1.0, 0.0, -(pan_s - pan0) * cam.fx],
                        [0.0, 1.0, (tilt_s - tilt0) * cam.fy]])
        view = cv2.warpAffine(bg, mat, (width, height), borderMode=cv2.BORDER_REPLICATE)
        view = view + rng.normal(0.0, 3.0, view.shape).astype(np.float32)
        img = np.clip(view, 0, 255).astype(np.uint8)

        if not killed:
            pan_t, tilt_t, depth = world_to_angles(pos)
            pan_s += 0.28 * (pan_t - pan_s)     # tracking servo: a visible lag, so the
            tilt_s += 0.28 * (tilt_t - tilt_s)  # drone drifts in frame and the camera chases
            try:
                px, py = world_to_pixel(pos, pan_s, tilt_s, cam)
            except ValueError:
                writer.write(img)
                continue
            span_px = cam.fx * wingspan_m / depth
            h = _screen_heading(pos, vel, pan_s, tilt_s)
            if h is not None:
                heading = h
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

            _draw_plane(img, px, py, span_px, heading)
            if in_frame:
                _draw_reticle(img, px, py, span_px * 0.8 + 14)
                _text(img, "TRACK", int(px + span_px * 0.8 + 18),
                      int(py - span_px * 0.8 - 6), (0, 230, 0))

        else:  # downed: ballistic fall + tumble, paint mark, smoke trail
            dead_vel[2] -= g * dt
            dead_vel[:2] *= 0.97
            dead_pos = dead_pos + dead_vel * dt
            tumble += 7.0 * dt
            try:
                px, py = world_to_pixel(dead_pos, pan_s, tilt_s, cam)  # frozen angles
                depth = float(np.linalg.norm(dead_pos))
                span_px = cam.fx * wingspan_m / depth
                if 0 <= px <= width and 0 <= py <= height:
                    trail.append((int(px), int(py)))
                    _draw_plane(img, px, py, span_px, heading + tumble, colour=(70, 65, 60))
                    cv2.circle(img, (int(px), int(py)), max(int(span_px * 0.22), 4),
                               (60, 120, 255), -1, cv2.LINE_AA)   # paint mark on the airframe
            except ValueError:
                pass

        # smoke trail behind a downed drone (older = fainter/smaller)
        recent = trail[-14:]
        for i, (tx, ty) in enumerate(recent):
            cv2.circle(img, (tx, ty), 2 + i // 3, (185, 185, 185), -1, cv2.LINE_AA)

        # paint balls in flight (yellow), then fade
        for tr in active_tracers:
            frac = min((k - tr["born"]) / 3.0, 1.0)
            tip = (int(gun_px[0] + (tr["impact"][0] - gun_px[0]) * frac),
                   int(gun_px[1] + (tr["impact"][1] - gun_px[1]) * frac))
            cv2.circle(img, tip, 3, (60, 220, 255), -1, cv2.LINE_AA)
        active_tracers = [t for t in active_tracers if k - t["born"] <= 4]

        # HUD
        rf = "rangefinder ON" if with_rangefinder else "size-only (no rangefinder)"
        status = "DOWN" if killed else "TRACK/FIRE"
        _text(img, f"{rf}   balls {shots}   {status}", 12, 26)
        if not killed:
            _text(img, f"range ~{float(np.linalg.norm(pos)):4.0f} m", 12, 52)
        else:
            _text(img, f"HIT at ball {hit_shot}, range {range_at_hit} m", 12, 52,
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
