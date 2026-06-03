"""Closed-loop tracking in simulation (Phase 1, iteration S4e).

Wires the whole S1-S4 stack into one feedback loop and measures the S4
definition of done: keep the target inside the central 50% of the frame for
>90% of the time (Cruise Wing, 30 m).

Per-frame data flow:

    actuator angles (now)
        -> SimSensor.detect  + SimRangeFinder.range     (sense at current angles)
        -> TargetEstimator   (lift to world, Kalman, lead point)
        -> PBVS / IBVS        (aim point -> pan/tilt command)
        -> SimActuator        (speed/accel-limited move, one dt)
        -> new angles (fed back next frame)

Acquisition (SEARCH) is out of scope here — that is the state machine in S5 — so
the platform starts pre-aimed at the target's first position; this loop measures
*tracking hold* quality once locked.

The holding metric uses the **true** target centroid (ground truth projected at
the live angles), not the noisy detection: it asks "is the platform actually
keeping the target centred", independent of detector noise.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from tracker.control.gimbal import IBVSGuidance, PBVSGuidance
from tracker.geometry import CameraModel, world_to_angles, world_to_pixel
from tracker.prediction.estimator import TargetEstimator
from tracker.simulation.drone_sim import TargetProfile, straight_pass
from tracker.simulation.platform_sim import SimActuator
from tracker.simulation.range_finder_sim import SimRangeFinder
from tracker.simulation.sensor_sim import SimSensor


@dataclass
class LoopResult:
    law: str
    in_frame_fraction: float   # of evaluated frames, target in central 50%
    n_evaluated: int           # frames where the true target was in the FOV
    mean_offset_frac: float    # mean centroid offset from centre (0=centred, 1=edge)
    max_offset_frac: float


def _in_central_50(px: float, py: float, cam: CameraModel) -> bool:
    return abs(px - cam.cx) <= 0.25 * cam.width and abs(py - cam.cy) <= 0.25 * cam.height


def run_closed_loop(
    profile: TargetProfile,
    *,
    law: str = "pbvs",
    fps: float = 60.0,
    latency_ms: float = 120.0,
    closest_m: float = 30.0,
    bearing_deg: float = 0.0,
    pre_s: float = 2.0,
    post_s: float = 2.0,
    noise: bool = True,
    seed: int = 0,
    warmup_frames: int = 30,
    cam: CameraModel | None = None,
) -> LoopResult:
    if law not in ("pbvs", "ibvs"):
        raise ValueError(f"law must be 'pbvs' or 'ibvs', got {law!r}")
    dt = 1.0 / fps
    cam = cam or CameraModel.from_fov(1920, 1080, hfov_deg=66.0)

    sim = straight_pass(profile, closest_m=closest_m, bearing_deg=bearing_deg,
                        pre_s=pre_s, post_s=post_s, dt=dt)
    pos = sim.as_arrays()["position"]

    current = {"angle": world_to_angles(pos[0])[:2]}  # pre-aimed at first point
    ang = lambda: current["angle"]  # noqa: E731

    latency_frames = round(latency_ms / 1000.0 * fps)
    sensor = SimSensor(
        cam, fps, pos, angle_provider=ang, wingspan_m=profile.wingspan_m,
        centroid_sigma_px=(3.0 if noise else 0.0),
        size_noise_pct=(10.0 if noise else 0.0),
        dropout_prob=(0.05 if noise else 0.0),
        latency_frames=latency_frames, seed=seed,
    )
    ranger = SimRangeFinder(pos, angle_provider=ang, error_pct=(3.0 if noise else 0.0),
                            beam_deg=8.0, max_range_m=200.0, seed=seed + 1)
    estimator = TargetEstimator(cam, dt, latency_s=latency_ms / 1000.0, model="cv")

    init_pan, init_tilt = current["angle"]
    actuator = SimActuator(dt=dt, init_pan=init_pan, init_tilt=init_tilt)

    pbvs = PBVSGuidance()
    ibvs = IBVSGuidance(cam, dt)

    # the detection handed out is latency_frames old; the range and the angles
    # used to lift it to a world point must be aligned to that same instant.
    angle_hist: deque[tuple[float, float]] = deque(maxlen=latency_frames + 1)
    range_hist: deque[float | None] = deque(maxlen=latency_frames + 1)

    n_eval = 0
    n_in = 0
    offsets: list[float] = []

    for k in range(len(pos)):
        pan, tilt = current["angle"]
        angle_hist.append((pan, tilt))
        frame = sensor.read()
        dets = sensor.detect(frame)
        range_hist.append(ranger.range())
        det = dets[0] if dets else None

        # measurement, range and pointing all aligned to capture time (k - latency)
        meas_pan, meas_tilt = angle_hist[0]
        meas_rng = range_hist[0]
        estimator.update(det, meas_rng, meas_pan, meas_tilt)

        if estimator.ready:
            if law == "pbvs":
                cmd_pan, cmd_tilt = pbvs.command(estimator.lead_point())
            else:  # ibvs: centre the detection, lead with the Kalman bearing rate
                if det is not None:
                    lead_pan, lead_tilt, _ = world_to_angles(estimator.lead_point())
                    cur_pan, cur_tilt, _ = world_to_angles(estimator.current_point)
                    ff = (lead_pan - cur_pan, lead_tilt - cur_tilt)
                    cmd_pan, cmd_tilt = ibvs.command(det.centroid, pan, tilt, ff)
                else:
                    cmd_pan, cmd_tilt = pan, tilt  # coast on the last setpoint
            actuator.command(cmd_pan, cmd_tilt)

        new_pan, new_tilt = actuator.state()
        current["angle"] = (new_pan, new_tilt)

        # holding metric on the TRUE centroid at the angles used this frame
        if k >= warmup_frames:
            try:
                px, py = world_to_pixel(pos[k], pan, tilt, cam)
            except ValueError:
                continue  # behind camera -> not trackable
            if 0.0 <= px <= cam.width and 0.0 <= py <= cam.height:
                n_eval += 1
                offset = max(abs(px - cam.cx) / (cam.width / 2),
                             abs(py - cam.cy) / (cam.height / 2))
                offsets.append(offset)
                if _in_central_50(px, py, cam):
                    n_in += 1

    frac = n_in / n_eval if n_eval else 0.0
    return LoopResult(
        law=law,
        in_frame_fraction=frac,
        n_evaluated=n_eval,
        mean_offset_frac=float(np.mean(offsets)) if offsets else 0.0,
        max_offset_frac=float(np.max(offsets)) if offsets else 0.0,
    )
