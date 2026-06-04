"""Active-engagement assessment over real (or rendered) video (branch C).

Runs the firing branch against **pixels from a video** instead of sim ground
truth: detect + track the drone, estimate range from its apparent size (the only
option without a rangefinder — brief §3.1, ±20-40 %), lift to a world track, solve
the ballistic intercept, score the single-shot hit probability (size-based error
budget, brief §7), and drive the fail-safe fire-control machine. It writes an
annotated video (track + HUD + shot animation), per-frame telemetry, and a JSON
summary.

This is the honest demonstrator of the project's central finding: range from a
monocular camera dominates the error, so P(hit) is low — you can *see* why a
rangefinder is the bottleneck. Co-located turret assumed (the mount points where
the camera looks); the camera's known elevation is ``cam_tilt_deg``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import degrees, radians
from pathlib import Path

import cv2
import numpy as np

from skyeye.core.datatypes import Detection
from skyeye.core.detector import MOG2Detector
from skyeye.core.geometry import CameraModel, world_to_angles, world_to_pixel
from skyeye.core.telemetry import TelemetryWriter, TrackRecord
from skyeye.core.tracker import MultiObjectTracker
from skyeye.firing.ballistics import BallisticsParams, solve_intercept
from skyeye.firing.calibration import linear_model
from skyeye.firing.error_budget import build_error_sources, p_hit, rss
from skyeye.firing.fire_control import FireControlMachine
from skyeye.firing.range_band import range_phit_band
from skyeye.firing.telemetry import FIRING_EXTRA_COLUMNS, RunMeta
from skyeye.params import load_params
from skyeye.platform.estimator import TargetEstimator
from skyeye.platform.telemetry import PLATFORM_EXTRA_COLUMNS
from skyeye.swifts.stabilize import StabilizedSource
from skyeye.swifts.video_source import VideoFileSource
from skyeye.swifts.virtual_gimbal import VirtualGimbal


@dataclass
class AssessSummary:
    video: str
    frames: int
    detected_frames: int
    wingspan_m: float
    hfov_deg: float
    range_source: str
    shots: int
    hits_sampled: int
    mean_p_hit: float
    mean_p_hit_with_rangefinder: float
    min_range_m: float | None
    stabilized: bool
    centered_view: bool
    note: str
    # Honest ambiguity band: range + P(hit) at closest approach swept over a grid
    # of size/FOV priors (None when nothing was detected). See range_band.py.
    range_band_m: tuple[float, float] | None = None
    p_hit_band: tuple[float, float] | None = None


@dataclass
class _Shot:
    """A fired shot, for the on-screen animation."""

    fire_frame: int
    intercept_px: tuple[int, int]
    impact_px: tuple[int, int]
    sigma_px: float
    hit: bool


def _pick_target(tracks):
    """The drone = the largest confirmed track (fall back to largest of any)."""
    if not tracks:
        return None
    confirmed = [t for t in tracks if getattr(t, "confirmed", False)]
    pool = confirmed or tracks
    return max(pool, key=lambda t: t.bbox[2] * t.bbox[3])


def _confidence_for(track, detections) -> float:
    """Confidence of the detection nearest the track centroid (else a default)."""
    if not detections:
        return 0.8
    tcx, tcy = track.centroid
    best = min(detections, key=lambda d: (d.centroid[0] - tcx) ** 2 + (d.centroid[1] - tcy) ** 2)
    return float(best.confidence)


def _bar(img, x, y, w, h, frac, colour):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * float(np.clip(frac, 0, 1))), y + h), colour, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (200, 200, 200), 1)


def _text(img, s, x, y):
    """White text with a black outline (readable over any sky)."""
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_hud(img, *, frame_idx, state, range_m, speed_mps, p_hit_val, shots, hits):
    h = img.shape[0]
    lines = [
        f"frame {frame_idx}   state {state}",
        f"range ~{range_m:5.1f} m (size-based)" if range_m else "range  --",
        f"speed ~{speed_mps:4.1f} m/s" if speed_mps is not None else "speed  --",
        f"shots {shots}  hits(sampled) {hits}",
    ]
    y = 26
    for ln in lines:
        _text(img, ln, 12, y)
        y += 26
    _text(img, f"P(hit) {p_hit_val:4.0%}", 12, h - 24)  # size-based, the real situation
    if p_hit_val > 0.4:
        colour = (0, 200, 0)
    elif p_hit_val > 0.15:
        colour = (0, 165, 255)
    else:
        colour = (40, 40, 220)
    _bar(img, 140, h - 38, 220, 18, p_hit_val, colour)


def _animate_shots(img, shots, frame_idx, gun_px, anim_frames=12):
    """Draw active shots: a tracer from the gun, then impact + dispersion ellipse."""
    for s in shots:
        age = frame_idx - s.fire_frame
        if age < 0 or age > anim_frames:
            continue
        frac = min(age / 4.0, 1.0)  # tracer reaches the target over ~4 frames
        tip = (int(gun_px[0] + (s.impact_px[0] - gun_px[0]) * frac),
               int(gun_px[1] + (s.impact_px[1] - gun_px[1]) * frac))
        cv2.line(img, gun_px, tip, (0, 255, 255), 2, cv2.LINE_AA)
        if frac >= 1.0:
            r = max(int(s.sigma_px), 3)
            cv2.ellipse(img, s.intercept_px, (r, r), 0, 0, 360, (200, 200, 200), 1, cv2.LINE_AA)
            colour = (0, 220, 0) if s.hit else (40, 40, 220)
            cv2.circle(img, s.impact_px, 5, colour, -1, cv2.LINE_AA)


def assess_video(
    video: str | Path,
    out_dir: str | Path,
    *,
    wingspan_m: float = 0.85,
    hfov_deg: float = 66.0,
    cam_tilt_deg: float = 0.0,
    latency_ms: float = 120.0,
    shot_cooldown_frames: int = 15,
    stabilize: bool = False,
    center: bool = False,
    zoom: float = 1.5,
    params=None,
    seed: int = 0,
) -> AssessSummary:
    """Assess engagement feasibility over ``video``; write annotated.mp4 + telemetry.

    ``stabilize`` compensates camera ego-motion first (so MOG2 works on shaky /
    follow-the-drone footage); ``center`` also writes ``centered.mp4``, a virtual
    gimbal view that holds the drone in frame centre.
    """
    params = params or load_params()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bp = BallisticsParams.from_params(params)
    calib = linear_model(
        offset_m_at_30m=float(params.value("systematic_offset_m_at_30m")),
        sigma_m_at_30m=float(params.value("dispersion_sigma_m_at_30m")),
    )
    r_eff = float(params.value("target_eff_size_factor")) * wingspan_m
    cam_tilt = radians(cam_tilt_deg)
    rng = np.random.default_rng(seed)

    detector = MOG2Detector()
    tracker = MultiObjectTracker()

    annot_path = out_dir / "annotated.mp4"
    csv_path = out_dir / "assess.csv"
    columns = PLATFORM_EXTRA_COLUMNS + FIRING_EXTRA_COLUMNS

    cam = estimator = writer = fcm = None
    centered_writer = gimbal = None
    shots: list[_Shot] = []
    p_hits: list[float] = []
    p_hits_rf: list[float] = []
    min_range = None
    min_range_seen = float("inf")
    past_closest = False
    last_shot_frame = -10**9
    n_frames = n_detected = n_hits = 0

    inner = VideoFileSource(video)
    src = StabilizedSource(inner) if stabilize else inner
    with src as s, TelemetryWriter(csv_path, extra_columns=columns) as log:
        fps = s.fps
        dt = 1.0 / fps
        for fi, frame in enumerate(s.frames()):
            n_frames += 1
            img = frame.image
            if cam is None:
                cam = CameraModel.from_fov(frame.width, frame.height, hfov_deg)
                estimator = TargetEstimator(cam, dt, latency_s=latency_ms / 1000.0, model="cv")
                writer = cv2.VideoWriter(str(annot_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (frame.width, frame.height))
                if center:
                    gimbal = VirtualGimbal(frame.width, frame.height, zoom=zoom)
                    centered_writer = cv2.VideoWriter(
                        str(out_dir / "centered.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (frame.width, frame.height))
                fcm = FireControlMachine(
                    dt,
                    gimbal_tolerance_deg=float(params.value("gimbal_fire_tolerance_deg")),
                    confidence_threshold=float(params.value("fire_confidence_threshold")),
                    abort_low_conf_s=float(params.value("abort_low_conf_s")),
                    max_range_m=max(float(params.value("max_engagement_range_m")), 80.0),
                    allowed_sector_half_deg=float(params.value("allowed_sector_half_deg")),
                )
                fcm.enable()
                fcm.start()
            gun_px = (frame.width // 2, frame.height - 1)

            detections = detector.detect(frame)
            tracks = tracker.update(detections)
            target = _pick_target(tracks)

            range_m = None
            p_hit_val = 0.0
            speed_mps = None
            solution = None
            det_obj = None
            if target is not None:
                n_detected += 1
                x, y, w, h = target.bbox
                conf = _confidence_for(target, detections)
                det_obj = Detection(bbox=target.bbox, confidence=conf, class_name="drone")
                range_m = float(np.clip(cam.fx * wingspan_m / max(w, 1.0), 3.0, 300.0))
                estimator.update(det_obj, range_m, 0.0, cam_tilt)

                sigma = rss(build_error_sources(range_m, bp, params=params, with_rangefinder=False))
                p_hit_val = p_hit(sigma, r_eff)
                p_hits.append(p_hit_val)
                p_hits_rf.append(p_hit(
                    rss(build_error_sources(range_m, bp, params=params, with_rangefinder=True)),
                    r_eff))
                if estimator.ready:
                    speed_mps = float(np.linalg.norm(estimator.velocity))
                    solution = solve_intercept(estimator.kf, fi * dt, bp, calib,
                                               latency_s=latency_ms / 1000.0)
                    # fire at closest approach (best shot): latch when range turns up
                    if range_m < min_range_seen:
                        min_range_seen = range_m
                    elif range_m > min_range_seen + 0.5:
                        past_closest = True
                    min_range = min_range_seen
            elif estimator.kf.initialised:
                estimator.kf.predict()  # coast through a brief miss

            target_bearing = degrees(world_to_angles(estimator.current_point)[0]) \
                if (estimator and estimator.ready) else 0.0
            aim_error = 0.0 if (solution and solution.converged) else 180.0
            state = fcm.update(
                detection=det_obj,
                range_m=range_m if (estimator and estimator.ready) else None,
                aim_error_deg=aim_error,
                fire_time_reached=past_closest,
                solution_converged=bool(solution and solution.converged),
                target_bearing_deg=target_bearing,
            )

            fired = False
            if (fcm.should_fire and solution is not None
                    and fi - last_shot_frame > shot_cooldown_frames):
                fired = True
                last_shot_frame = fi
                inter_px = _safe_pixel(solution.intercept_point_world, cam_tilt, cam,
                                       frame.width, frame.height)
                sigma_m = rss(build_error_sources(range_m, bp, params=params,
                                                  with_rangefinder=False))
                sigma_px = sigma_m * cam.fx / range_m
                # sample one outcome consistent with the error budget + dispersion
                miss = rng.normal(0.0, sigma_m, size=2)
                hit = bool(np.hypot(*miss) <= r_eff)
                impact_px = (int(inter_px[0] + miss[0] * cam.fx / range_m),
                             int(inter_px[1] + miss[1] * cam.fx / range_m))
                shots.append(_Shot(fi, inter_px, impact_px, sigma_px, hit))
                n_hits += int(hit)

            # ---- draw ----
            if target is not None:
                x, y, w, h = (int(v) for v in target.bbox)
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 230, 0), 2)
                cv2.putText(img, f"drone#{target.id}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 230, 0), 1, cv2.LINE_AA)
            _animate_shots(img, shots, fi, gun_px)
            if centered_writer is not None:  # virtual gimbal view (no HUD), before HUD draw
                tgt = target.centroid if target is not None else None
                centered_writer.write(gimbal.view(img.copy(), tgt))
            _draw_hud(img, frame_idx=fi, state=str(state), range_m=range_m,
                      speed_mps=speed_mps, p_hit_val=p_hit_val, shots=len(shots), hits=n_hits)
            writer.write(img)

            # ---- telemetry ----
            _log_row(log, fi, fi * 1000.0 * dt, target, det_obj, range_m, solution,
                     state, fired, cam, cam_tilt)

    if writer is not None:
        writer.release()
    if centered_writer is not None:
        centered_writer.release()

    band = (range_phit_band(min_range, wingspan_m, hfov_deg, bp, params)
            if min_range is not None else None)

    summary = AssessSummary(
        video=str(video), frames=n_frames, detected_frames=n_detected,
        wingspan_m=wingspan_m, hfov_deg=hfov_deg, range_source="size-based (no rangefinder)",
        shots=len(shots), hits_sampled=n_hits,
        mean_p_hit=float(np.mean(p_hits)) if p_hits else 0.0,
        mean_p_hit_with_rangefinder=float(np.mean(p_hits_rf)) if p_hits_rf else 0.0,
        min_range_m=(None if min_range is None else round(min_range, 1)),
        stabilized=stabilize,
        centered_view=center,
        note=("Range is estimated from apparent size (mono camera, no rangefinder), "
              "±20-40% — this dominates the error, so P(hit) is low. That is the point: "
              "it shows range as the bottleneck (brief §7)."),
        range_band_m=(None if band is None else band["range_m"]),
        p_hit_band=(None if band is None else band["p_hit"]),
    )
    RunMeta(target_profile="drone", distance_m=summary.min_range_m or 0.0,
            hits=n_hits, shots=len(shots), weather="video",
            notes=summary.note).write(csv_path)
    (out_dir / "assess.json").write_text(_json(summary), encoding="utf-8")
    return summary


def _safe_pixel(world_pt, cam_tilt, cam, width, height):
    try:
        px, py = world_to_pixel(world_pt, 0.0, cam_tilt, cam)
    except ValueError:
        return (width // 2, height // 2)
    return (int(np.clip(px, 0, width - 1)), int(np.clip(py, 0, height - 1)))


def _log_row(log, fi, t_ms, target, det_obj, range_m, solution, state, fired, cam, cam_tilt):
    rec = TrackRecord(frame_idx=fi, t_ms=t_ms, n_tracks=1 if target else 0)
    if target is not None:
        rec.track_id = target.id
        rec.cx, rec.cy = target.centroid
        rec.area = target.bbox[2] * target.bbox[3]
        rec.confidence = det_obj.confidence if det_obj else None
    ip = solution.intercept_point_world if solution is not None else (None, None, None)
    log.write(
        rec,
        pan_cmd=None, pan_actual=0.0, tilt_cmd=None, tilt_actual=degrees(cam_tilt),
        range_m=range_m, range_source="size", state=str(state),
        intercept_x=ip[0], intercept_y=ip[1], intercept_z=ip[2],
        intercept_t=(solution.fire_time_s if solution else None),
        fire_state=str(state), fired=int(fired),
    )


def _json(summary: AssessSummary) -> str:
    import json
    return json.dumps(asdict(summary), indent=2, ensure_ascii=False)
