"""Render a static-camera sky clip with a crossing fixed-wing drone (demo input).

The active-engagement video assessor (``skyeye.firing.video_assess``) is built to
run on **real** footage from a tripod camera watching a drone fly past. Such clips
are hard to source in a sandbox (general video hosts are blocked; real drone clips
are usually moving-camera and fail background subtraction), so this renderer
produces a faithful stand-in under the *same* conditions the pipeline targets:

* a fixed camera (so MOG2 background subtraction works),
* a fixed-wing silhouette sized by true geometry (``fx * wingspan / depth``),
* the projection consistent with ``skyeye.core.geometry`` so the assessor's
  size-based range estimate can be checked against ground truth.

It is a *renderer* (writes pixels to mp4), not the sim sensor — the assessor then
detects/tracks it from pixels exactly as it would real video. Swap in any real
clip and the rest of the pipeline is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path

import cv2
import numpy as np

from skyeye.core.geometry import CameraModel, world_to_pixel
from skyeye.simulation.target_sim import CRUISE_WING, TargetProfile, straight_pass


@dataclass
class ClipMeta:
    """Ground truth for a rendered clip (lets the assessor be validated)."""

    path: Path
    fps: float
    width: int
    height: int
    hfov_deg: float
    cam_tilt_deg: float
    wingspan_m: float
    profile: str
    closest_m: float


def _sky_background(width: int, height: int, seed: int) -> np.ndarray:
    """A fixed sky: vertical gradient + a few soft clouds (learned as background)."""
    rng = np.random.default_rng(seed)
    top = np.array([150, 110, 70], np.float32)      # BGR, deeper blue up high
    bottom = np.array([235, 215, 190], np.float32)   # pale near the horizon
    ramp = np.linspace(0.0, 1.0, height)[:, None, None]
    bg = (top[None, None, :] * (1 - ramp) + bottom[None, None, :] * ramp)
    bg = np.repeat(bg, width, axis=1).astype(np.float32)
    for _ in range(4):  # soft static clouds
        cx, cy = rng.integers(0, width), rng.integers(0, height // 2)
        ax, ay = rng.integers(40, 120), rng.integers(15, 40)
        cloud = np.zeros((height, width), np.float32)
        cv2.ellipse(cloud, (int(cx), int(cy)), (int(ax), int(ay)), 0, 0, 360, 1.0, -1)
        cloud = cv2.GaussianBlur(cloud, (0, 0), 25)[..., None]
        bg = bg * (1 - 0.5 * cloud) + np.array([245, 245, 245], np.float32) * (0.5 * cloud)
    return bg


def _draw_drone(img: np.ndarray, px: float, py: float, span_px: float) -> None:
    """Draw a dark fixed-wing silhouette (wing line + fuselage) at a pixel."""
    span = max(span_px, 4.0)
    colour = (55, 50, 48)
    p1 = (int(px - span / 2), int(py))
    p2 = (int(px + span / 2), int(py))
    cv2.line(img, p1, p2, colour, max(int(span * 0.10), 2), cv2.LINE_AA)  # wing
    cv2.ellipse(img, (int(px), int(py)), (max(int(span * 0.22), 2), max(int(span * 0.08), 1)),
                0, 0, 360, colour, -1, cv2.LINE_AA)                        # fuselage


def render_drone_clip(
    out_path: str | Path,
    *,
    profile: TargetProfile = CRUISE_WING,
    closest_m: float = 30.0,
    width: int = 1280,
    height: int = 720,
    hfov_deg: float = 66.0,
    fps: float = 30.0,
    pre_s: float = 1.5,
    post_s: float = 1.5,
    noise_sigma: float = 3.0,
    seed: int = 0,
) -> ClipMeta:
    """Render the clip and return its ground-truth :class:`ClipMeta`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cam = CameraModel.from_fov(width, height, hfov_deg)
    cam_tilt = atan2(profile.altitude_m, closest_m)  # tripod aimed at the fly-by

    sim = straight_pass(profile, closest_m=closest_m, pre_s=pre_s, post_s=post_s,
                        dt=1.0 / fps)
    pos = sim.as_arrays()["position"]
    bg = _sky_background(width, height, seed)
    rng = np.random.default_rng(seed + 1)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (width, height))
    for p in pos:
        frame = bg + rng.normal(0.0, noise_sigma, bg.shape).astype(np.float32)
        try:
            px, py = world_to_pixel(p, 0.0, cam_tilt, cam)
        except ValueError:
            px = py = -1.0  # behind the camera -> drone not visible this frame
        depth = float(np.linalg.norm(p))
        span_px = cam.fx * profile.wingspan_m / depth
        img = np.clip(frame, 0, 255).astype(np.uint8)
        if 0 <= px <= width and 0 <= py <= height:
            _draw_drone(img, px, py, span_px)
        writer.write(img)
    writer.release()

    return ClipMeta(
        path=out_path, fps=fps, width=width, height=height, hfov_deg=hfov_deg,
        cam_tilt_deg=degrees(cam_tilt), wingspan_m=profile.wingspan_m,
        profile=profile.name, closest_m=closest_m,
    )


if __name__ == "__main__":
    meta = render_drone_clip("runs/demo_drone.mp4")
    print(f"wrote {meta.path} ({meta.width}x{meta.height} @ {meta.fps}fps, "
          f"cam tilt {meta.cam_tilt_deg:.1f}°, wingspan {meta.wingspan_m} m)")
