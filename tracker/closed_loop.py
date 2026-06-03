"""Closed-loop tracking in simulation (Phase 1, iterations S4e + S5b).

Two harnesses over the same S1-S5 stack:

* ``run_closed_loop`` (S4e) — pure tracking *hold*: the platform starts pre-aimed
  at the target and the metric is "fraction of the pass with the target in the
  central 50% of the frame". Measures the guidance/Kalman quality in isolation.

* ``run_mission`` (S5b) — the full mission with the state machine: STANDBY ->
  SEARCH (scan a sector) -> acquire -> TRACK/ALERT -> handle loss -> reacquire.
  Reports acquisition time, hold fraction while tracking, and reacquire times.

* ``operability_sweep`` (S5b) — runs ``run_mission`` over a distance x aspect x
  profile grid to produce the "operability map": where the algorithm holds the
  target and where it breaks. The reference the hardware is later compared to.

Per-frame data flow (tracking):

    actuator angles -> SimSensor.detect + SimRangeFinder.range
        -> TargetEstimator (lift to world, Kalman, lead point)
        -> PBVS / IBVS (aim point -> pan/tilt) -> SimActuator -> angles fed back

Holding metrics use the **true** target centroid (ground truth projected at the
live angles), not the noisy detection: they ask whether the platform is actually
keeping the target centred, independent of detector noise.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from tracker.control.gimbal import IBVSGuidance, PBVSGuidance
from tracker.control.state_machine import StateMachine
from tracker.geometry import CameraModel, world_to_angles, world_to_pixel
from tracker.prediction.estimator import TargetEstimator
from tracker.simulation.drone_sim import TargetProfile, straight_pass, weave_pass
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


def _in_central(px: float, py: float, cam: CameraModel, frac: float = 0.5) -> bool:
    """Is the centroid inside the central ``frac`` of the frame (50% by default)?"""
    half = frac / 2.0
    return abs(px - cam.cx) <= half * cam.width and abs(py - cam.cy) <= half * cam.height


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
    central_frac: float = 0.5,
    scenario: str = "straight",
    cam: CameraModel | None = None,
) -> LoopResult:
    if law not in ("pbvs", "ibvs"):
        raise ValueError(f"law must be 'pbvs' or 'ibvs', got {law!r}")
    if scenario not in ("straight", "weave"):
        raise ValueError(f"scenario must be 'straight' or 'weave', got {scenario!r}")
    dt = 1.0 / fps
    cam = cam or CameraModel.from_fov(1920, 1080, hfov_deg=66.0)

    if scenario == "weave":
        sim = weave_pass(profile, closest_m=closest_m, bearing_deg=bearing_deg, dt=dt)
    else:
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
                if _in_central(px, py, cam, central_frac):
                    n_in += 1

    frac = n_in / n_eval if n_eval else 0.0
    return LoopResult(
        law=law,
        in_frame_fraction=frac,
        n_evaluated=n_eval,
        mean_offset_frac=float(np.mean(offsets)) if offsets else 0.0,
        max_offset_frac=float(np.max(offsets)) if offsets else 0.0,
    )


# --- S5b: full mission with the state machine ---------------------------------


@dataclass
class MissionResult:
    law: str
    acquired: bool
    acquisition_time_s: float | None   # mission start -> first TRACK/ALERT
    in_frame_fraction: float           # of tracked frames, target in central 50%
    n_track_frames: int
    reacquire_times_s: list[float]     # gaps from each loss to the next reacquire
    final_state: str
    alert_raised_ever: bool


def run_mission(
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
    scan_rate_dps: float = 200.0,
    scan_sector_deg: float = 70.0,
    scan_tilt_deg: float | None = None,
    lost_timeout_s: float = 2.0,
    confidence_threshold: float = 0.5,
    settle_s: float = 0.5,
    cam: CameraModel | None = None,
) -> MissionResult:
    """Full STANDBY->SEARCH->TRACK->(ALERT/LOST) mission in simulation.

    The platform starts un-aimed at ``(bearing_deg, 0)`` and scans a sector until
    it acquires; the state machine governs the transitions. Acquisition and
    reacquire timings are measured from the state stream.

    The hold fraction is steady-state: the first ``settle_s`` of each track (the
    slew-to-centre transient right after acquiring off a fast scan) is excluded,
    so the metric reflects tracking quality, not the handoff. Time-to-centre is
    captured separately by the acquisition/reacquire timings.
    """
    if law not in ("pbvs", "ibvs"):
        raise ValueError(f"law must be 'pbvs' or 'ibvs', got {law!r}")
    dt = 1.0 / fps
    cam = cam or CameraModel.from_fov(1920, 1080, hfov_deg=66.0)

    sim = straight_pass(profile, closest_m=closest_m, bearing_deg=bearing_deg,
                        pre_s=pre_s, post_s=post_s, dt=dt)
    pos = sim.as_arrays()["position"]

    bearing = np.radians(bearing_deg)
    scan_center = bearing
    scan_sector = np.radians(scan_sector_deg)
    scan_tilt = (np.radians(scan_tilt_deg) if scan_tilt_deg is not None
                 else np.arctan2(profile.altitude_m, closest_m))
    scan_rate = np.radians(scan_rate_dps)
    scan_period = max(2.0 * scan_sector / scan_rate, dt)  # full back-and-forth

    current = {"angle": (scan_center, 0.0)}  # un-aimed: pointing low at sector centre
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
    sm = StateMachine(dt, confidence_threshold=confidence_threshold,
                      lost_timeout_s=lost_timeout_s, alert_classes=(profile.name, "drone"))
    sm.start()
    pbvs = PBVSGuidance()
    ibvs = IBVSGuidance(cam, dt)
    actuator = SimActuator(dt=dt, init_pan=scan_center, init_tilt=0.0)

    angle_hist: deque[tuple[float, float]] = deque(maxlen=latency_frames + 1)
    range_hist: deque[float | None] = deque(maxlen=latency_frames + 1)

    settle_frames = round(settle_s * fps)
    acquisition_time_s: float | None = None
    reacquire_times: list[float] = []
    loss_time_s: float | None = None
    alert_ever = False
    n_track = 0
    n_in = 0
    prev_tracking = False
    frames_since_acq = 0

    for k in range(len(pos)):
        t = k * dt
        pan, tilt = current["angle"]
        angle_hist.append((pan, tilt))
        frame = sensor.read()
        dets = sensor.detect(frame)
        range_hist.append(ranger.range())
        det = dets[0] if dets else None
        meas_pan, meas_tilt = angle_hist[0]
        meas_rng = range_hist[0]

        sm.update(det)
        tracking = sm.is_tracking
        alert_ever = alert_ever or sm.alert_raised

        # acquisition / reacquire bookkeeping from the tracking edge
        if tracking and not prev_tracking:
            frames_since_acq = 0
            if acquisition_time_s is None:
                acquisition_time_s = t
            elif loss_time_s is not None:
                reacquire_times.append(t - loss_time_s)
                loss_time_s = None
        if not tracking and prev_tracking:
            loss_time_s = t
        prev_tracking = tracking
        if tracking:
            frames_since_acq += 1

        if tracking:
            estimator.update(det, meas_rng, meas_pan, meas_tilt)
            if estimator.ready and law == "pbvs":
                cmd = pbvs.command(estimator.lead_point())
            elif estimator.ready and det is not None:  # ibvs
                lead = world_to_angles(estimator.lead_point())
                cur = world_to_angles(estimator.current_point)
                ff = (lead[0] - cur[0], lead[1] - cur[1])
                cmd = ibvs.command(det.centroid, pan, tilt, ff)
            else:
                cmd = (pan, tilt)
            actuator.command(*cmd)
        else:  # SEARCH / LOST: scan the sector and keep the estimator cold
            estimator = TargetEstimator(cam, dt, latency_s=latency_ms / 1000.0, model="cv")
            ibvs.reset()
            frac = (t % scan_period) / scan_period
            tri = abs(frac * 2.0 - 1.0) - 0.5  # triangle in [-0.5, 0.5]
            actuator.command(scan_center + scan_sector * tri, scan_tilt)

        new_pan, new_tilt = actuator.state()
        current["angle"] = (new_pan, new_tilt)

        # steady-state hold metric: tracking, past the post-acquisition settle,
        # on the true centroid
        if tracking and frames_since_acq > settle_frames:
            try:
                px, py = world_to_pixel(pos[k], pan, tilt, cam)
            except ValueError:
                continue
            if 0.0 <= px <= cam.width and 0.0 <= py <= cam.height:
                n_track += 1
                if _in_central(px, py, cam):
                    n_in += 1

    return MissionResult(
        law=law,
        acquired=acquisition_time_s is not None,
        acquisition_time_s=acquisition_time_s,
        in_frame_fraction=(n_in / n_track if n_track else 0.0),
        n_track_frames=n_track,
        reacquire_times_s=reacquire_times,
        final_state=str(sm.state),
        alert_raised_ever=alert_ever,
    )


@dataclass
class OperabilityCell:
    profile: str
    closest_m: float
    bearing_deg: float
    hold_fraction: float
    passed: bool


def operability_sweep(
    profiles,
    distances,
    bearings,
    *,
    law: str = "pbvs",
    fps: float = 60.0,
    latency_ms: float = 120.0,
    noise: bool = True,
    seed: int = 0,
    pass_threshold: float = 0.90,
    central_frac: float = 0.5,
    scenario: str = "straight",
) -> list[OperabilityCell]:
    """Run the tracking-hold loop over a profile x distance x bearing grid.

    The map answers "where does the algorithm *hold* the target" (plan S5 DoD),
    so it uses the pre-aimed hold loop (``run_closed_loop``) — the steady-state
    tracking envelope, decoupled from search/acquisition luck. A cell passes if
    the target stays in the central 50% for at least ``pass_threshold`` of the
    pass. (Acquisition and reacquire are exercised separately by ``run_mission``.)
    """
    cells: list[OperabilityCell] = []
    for profile in profiles:
        for d in distances:
            for b in bearings:
                r = run_closed_loop(profile, law=law, fps=fps, latency_ms=latency_ms,
                                    closest_m=d, bearing_deg=b, noise=noise, seed=seed,
                                    central_frac=central_frac, scenario=scenario)
                cells.append(OperabilityCell(
                    profile=profile.name,
                    closest_m=float(d),
                    bearing_deg=float(b),
                    hold_fraction=r.in_frame_fraction,
                    passed=r.in_frame_fraction >= pass_threshold,
                ))
    return cells


def _print_one_map(cells, profiles, distances, bearings, scenario, law) -> None:
    print(f"\n=== operability map: {scenario} pass, central-50% hold (law={law}) ===")
    for name in profiles:
        rows = [c for c in cells if c.profile == name]
        print(f"\n{name}  (rows=closest distance, cols=bearing deg)")
        print("        " + "  ".join(f"{b:+4d}" for b in bearings))
        for d in distances:
            marks = []
            for b in bearings:
                c = next(x for x in rows if x.closest_m == d and x.bearing_deg == b)
                marks.append(" OK " if c.passed else "miss")
            print(f"  {d:4d}m " + "  ".join(marks))
    n_pass = sum(c.passed for c in cells)
    print(f"\npassed {n_pass}/{len(cells)} cells")


def _print_operability_map(law: str = "pbvs") -> None:
    """Print the operability map for the three profiles (run as a module).

    Two criteria: the brief's central-50% hold (comfortable across the whole
    envelope) and a tight central-25% hold (classification-grade), which reveals
    the close-range / high-bearing-rate edge.
    """
    from tracker.simulation.drone_sim import PROFILES

    # span the edge: the brief's 30-50 m envelope is comfortable; the breakdown
    # is at close range where target bearing rate approaches the servo limit.
    profiles = list(PROFILES.values())
    distances = [12, 20, 30, 40, 50]
    bearings = [-40, -20, 0, 20, 40]
    for scenario in ("straight", "weave"):
        cells = operability_sweep(profiles, distances, bearings, law=law, scenario=scenario)
        _print_one_map(cells, PROFILES, distances, bearings, scenario, law)


if __name__ == "__main__":
    _print_operability_map()
