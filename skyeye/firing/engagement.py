"""Engagement loop + hit-probability matrix (branch C; brief §11).

The firing analogue of ``skyeye.platform.control``: ``run_engagement`` is one pass
through the full S1-S5 stack plus ballistics, the fire-control machine and the sim
trigger, and ``hit_probability_sweep`` runs it over a profile x distance grid to
produce the brief's hit-probability matrix — both the analytic estimate (the §7
error budget) and the empirical rate (Monte-Carlo over the loop), compared to the
§11 targets.

Per-frame data flow (mirrors ``run_closed_loop``, with the firing tail added):

    actuator angles -> SimSensor.detect + SimRangeFinder.range
        -> TargetEstimator (lift to world, Kalman)
        -> solve_intercept (ballistic lead) -> PBVS aim -> SimActuator
        -> FireControlMachine(aim error, fire window, fail-safe guards)
        -> SimTrigger.fire -> sample_impact / is_hit (ground-truth score)

Holding/scoring use the **true** target trajectory, not the noisy detection, so the
hit/miss reflects the estimator+ballistics quality rather than detector noise.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import acos, degrees

import numpy as np

from skyeye.core.geometry import CameraModel, camera_basis, world_to_angles
from skyeye.core.telemetry import TelemetryWriter, TrackRecord
from skyeye.firing.ballistics import BallisticsParams, solve_intercept
from skyeye.firing.calibration import CalibrationModel, linear_model
from skyeye.firing.error_budget import hit_probability
from skyeye.firing.fire_control import FireControlMachine, FireState
from skyeye.params import Params, load_params
from skyeye.platform.estimator import TargetEstimator
from skyeye.platform.gimbal import PBVSGuidance
from skyeye.simulation.platform_sim import SimActuator
from skyeye.simulation.range_finder_sim import SimRangeFinder
from skyeye.simulation.sensor_sim import SimSensor
from skyeye.simulation.target_sim import PROFILES, TargetProfile, straight_pass
from skyeye.simulation.trigger_sim import SimTrigger, is_hit, sample_impact

# Brief §11 hit-probability targets (with rangefinder, straight flight). None = n/a.
SECTION_11_TARGETS: dict[float, dict[str, float | None]] = {
    20.0: {"slow_trainer": 0.80, "cruise_wing": 0.60, "high_perf": 0.40},
    30.0: {"slow_trainer": 0.60, "cruise_wing": 0.40, "high_perf": 0.20},
    40.0: {"slow_trainer": 0.40, "cruise_wing": 0.20, "high_perf": 0.10},
    50.0: {"slow_trainer": 0.20, "cruise_wing": 0.10, "high_perf": None},
}


@dataclass
class EngagementResult:
    fired: bool
    hit: bool
    shots: int
    hits: int
    intercept_point: np.ndarray | None
    fire_time_s: float | None
    final_state: str
    miss_distance_m: float | None


class _BiasedRangeFinder:
    """Wraps a noise-free ``SimRangeFinder`` with a per-engagement accuracy bias.

    The brief's range error (±% with/without a rangefinder) is an *accuracy* figure
    — a bias that persists for the engagement — not per-frame jitter a filter can
    average away. Modelling it as a constant multiplicative bias (drawn once) is
    what makes the empirical miss match the §7 error budget.
    """

    def __init__(self, inner, bias: float):
        self._inner = inner
        self._bias = float(bias)

    def range(self) -> float | None:
        r = self._inner.range()
        return None if r is None else r * self._bias


def _calibration_from_params(params: Params) -> CalibrationModel:
    return linear_model(
        offset_m_at_30m=float(params.value("systematic_offset_m_at_30m")),
        sigma_m_at_30m=float(params.value("dispersion_sigma_m_at_30m")),
    )


def _aim_error_deg(pan: float, tilt: float, aim_pan: float, aim_tilt: float) -> float:
    """Great-circle angle between the current bore and the aim direction (deg)."""
    f_cur = camera_basis(pan, tilt)[2]
    f_aim = camera_basis(aim_pan, aim_tilt)[2]
    return degrees(acos(float(np.clip(f_cur @ f_aim, -1.0, 1.0))))


def _true_target_at(pos: np.ndarray, idx: int) -> np.ndarray:
    """Ground-truth target position at frame ``idx``, extrapolated past the end."""
    n = len(pos)
    if idx < n:
        return pos[idx]
    step = pos[-1] - pos[-2]
    return pos[-1] + step * (idx - (n - 1))


def _log_frame(log, k, t, det, range_est, pan, tilt, solution, state, fired) -> None:
    """Write one telemetry row (base + platform + firing columns, brief §10)."""
    rec = TrackRecord(frame_idx=k, t_ms=t * 1000.0, n_tracks=1 if det else 0)
    if det is not None:
        rec.track_id = 0
        rec.cx, rec.cy = det.centroid
        _, _, bw, bh = det.bbox
        rec.area = bw * bh
        rec.confidence = det.confidence
    ip = solution.intercept_point_world if solution is not None else (None, None, None)
    log.write(
        rec,
        pan_cmd=(world_to_angles(solution.aim_point_world)[0] if solution else None),
        pan_actual=pan,
        tilt_cmd=(world_to_angles(solution.aim_point_world)[1] if solution else None),
        tilt_actual=tilt,
        range_m=range_est,
        range_source=("lidar" if range_est is not None else None),
        state=str(state),
        intercept_x=ip[0],
        intercept_y=ip[1],
        intercept_z=ip[2],
        intercept_t=(solution.fire_time_s if solution else None),
        fire_state=str(state),
        fired=int(fired),
    )


def run_engagement(
    profile: TargetProfile,
    *,
    closest_m: float = 30.0,
    bearing_deg: float = 0.0,
    fps: float = 60.0,
    latency_ms: float = 120.0,
    noise: bool = True,
    seed: int = 0,
    with_rangefinder: bool = True,
    pre_s: float = 1.5,
    post_s: float = 1.5,
    cam: CameraModel | None = None,
    params: Params | None = None,
    log: TelemetryWriter | None = None,
) -> EngagementResult:
    """One single-shot engagement pass against a straight crossing target.

    If ``log`` (an open ``TelemetryWriter`` with the platform + firing extra
    columns) is supplied, one row per frame is written in the brief §10 schema.
    """
    params = params or load_params()
    dt = 1.0 / fps
    cam = cam or CameraModel.from_fov(1920, 1080, hfov_deg=66.0)
    bp = BallisticsParams.from_params(params)
    calib = _calibration_from_params(params)
    r_eff = float(params.value("target_eff_size_factor")) * profile.wingspan_m
    latency_s = latency_ms / 1000.0

    sim = straight_pass(profile, closest_m=closest_m, bearing_deg=bearing_deg,
                        pre_s=pre_s, post_s=post_s, dt=dt)
    pos = sim.as_arrays()["position"]

    current = {"angle": world_to_angles(pos[0])[:2]}  # pre-aimed at first point
    ang = lambda: current["angle"]  # noqa: E731

    start_range = float(np.linalg.norm(pos[0]))
    latency_frames = round(latency_s * fps)
    # Cover the whole approach: the rangefinder and the fire-control range guard
    # must not spuriously fire just because the target starts beyond the working
    # envelope — the shot is taken at closest approach (range ≈ closest_m). The
    # range-guard fail-safe itself is exercised in tests/test_fire_control.py.
    rng_max = max(float(params.value("max_engagement_range_m")) + 10.0, start_range + 10.0)
    engage_max = max(float(params.value("max_engagement_range_m")), start_range + 5.0)
    sensor = SimSensor(
        cam, fps, pos, angle_provider=ang, wingspan_m=profile.wingspan_m,
        centroid_sigma_px=(3.0 if noise else 0.0),
        size_noise_pct=(10.0 if noise else 0.0),
        dropout_prob=(0.05 if noise else 0.0),
        latency_frames=latency_frames, seed=seed,
    )
    range_err = (float(params.value("range_error_pct")) if with_rangefinder
                 else float(params.value("no_rangefinder_error_pct")))
    range_bias = (1.0 + np.random.default_rng(seed + 3).normal(0.0, range_err / 100.0)
                  if noise else 1.0)
    ranger = _BiasedRangeFinder(
        SimRangeFinder(pos, angle_provider=ang, error_pct=0.0, beam_deg=8.0,
                       max_range_m=rng_max, seed=seed + 1),
        range_bias,
    )
    estimator = TargetEstimator(cam, dt, latency_s=latency_s, model="cv")
    init_pan, init_tilt = current["angle"]
    actuator = SimActuator.from_params(params, dt=dt, init_pan=init_pan, init_tilt=init_tilt)
    pbvs = PBVSGuidance()

    fcm = FireControlMachine(
        dt,
        gimbal_tolerance_deg=float(params.value("gimbal_fire_tolerance_deg")),
        confidence_threshold=float(params.value("fire_confidence_threshold")),
        abort_low_conf_s=float(params.value("abort_low_conf_s")),
        max_range_m=engage_max,
        allowed_sector_half_deg=float(params.value("allowed_sector_half_deg")),
    )
    fcm.enable()
    fcm.start()
    trigger = SimTrigger()
    trigger.arm(True)
    impact_rng = np.random.default_rng(seed + 2)

    angle_hist: deque[tuple[float, float]] = deque(maxlen=latency_frames + 1)
    range_hist: deque[float | None] = deque(maxlen=latency_frames + 1)

    min_range_seen = float("inf")
    past_closest = False
    shots = hits = 0
    result_fired = False
    intercept_point: np.ndarray | None = None
    fire_time_s: float | None = None
    miss_distance_m: float | None = None
    did_hit = False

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

        estimator.update(det, meas_rng, meas_pan, meas_tilt)

        # ballistic firing solution + aim
        solution = None
        aim_error_deg = 180.0
        range_est = None
        target_bearing_deg = 0.0
        if estimator.ready:
            range_est = float(np.linalg.norm(estimator.current_point))
            target_bearing_deg = degrees(world_to_angles(estimator.current_point)[0])
            solution = solve_intercept(estimator.kf, t, bp, calib, latency_s=latency_s)
            aim_pan, aim_tilt, _ = world_to_angles(solution.aim_point_world)
            actuator.command(*pbvs.command(solution.aim_point_world))
            aim_error_deg = _aim_error_deg(pan, tilt, aim_pan, aim_tilt)

        # Fire at closest approach: take the best shot (minimum range -> maximum
        # target size). Detect it from the estimated-range trend — once the range
        # starts increasing again the target has passed its closest point. Latched
        # so the first aligned frame at/after closest takes the shot.
        if range_est is not None:
            if range_est < min_range_seen:
                min_range_seen = range_est
            elif range_est > min_range_seen + 0.5 and estimator.ready:
                past_closest = True
        fire_time_reached = past_closest

        state = fcm.update(
            detection=det,
            range_m=range_est,
            aim_error_deg=aim_error_deg,
            fire_time_reached=fire_time_reached,
            solution_converged=bool(solution and solution.converged),
            target_bearing_deg=target_bearing_deg,
        )

        fire_now = fcm.should_fire and not result_fired and solution is not None
        if fire_now:
            trigger.fire(t * 1000.0)
            shots += 1
            result_fired = True
            intercept_point = solution.intercept_point_world
            fire_time_s = solution.fire_time_s
            impact_k = k + round((bp.trigger_delay_s + solution.tof_s) / dt)
            true_target = _true_target_at(pos, impact_k)
            disp = calib if noise else linear_model(offset_m_at_30m=0.0, sigma_m_at_30m=0.0)
            impact = sample_impact(intercept_point, float(np.linalg.norm(intercept_point)),
                                   disp, bp, impact_rng)
            miss_distance_m = float(np.linalg.norm(impact - true_target))
            did_hit = is_hit(impact, true_target, r_eff)
            hits += int(did_hit)

        if log is not None:
            _log_frame(log, k, t, det, range_est, pan, tilt, solution, state, fire_now)

        if fire_now:
            break

        new_pan, new_tilt = actuator.state()
        current["angle"] = (new_pan, new_tilt)

    return EngagementResult(
        fired=result_fired,
        hit=did_hit,
        shots=shots,
        hits=hits,
        intercept_point=intercept_point,
        fire_time_s=fire_time_s,
        final_state=str(fcm.state if not result_fired else FireState.FIRE),
        miss_distance_m=miss_distance_m,
    )


@dataclass
class HitCell:
    profile: str
    range_m: float
    p_hit: float                  # analytic (error budget)
    empirical_hit_rate: float     # Monte-Carlo over the loop
    target: float | None          # brief §11 cell
    passed: bool                  # analytic p_hit meets the target


def hit_probability_sweep(
    profiles,
    distances,
    *,
    params: Params | None = None,
    with_rangefinder: bool = True,
    n_runs: int = 100,
    fps: float = 60.0,
    latency_ms: float = 120.0,
) -> list[HitCell]:
    """Analytic p_hit + empirical rate over a profile x distance grid (brief §11)."""
    params = params or load_params()
    bp = BallisticsParams.from_params(params)
    cells: list[HitCell] = []
    for profile in profiles:
        for d in distances:
            p = hit_probability(float(d), profile, bp, params=params,
                                with_rangefinder=with_rangefinder)
            hit_count = 0
            for s in range(n_runs):
                r = run_engagement(profile, closest_m=float(d), fps=fps,
                                   latency_ms=latency_ms, noise=True, seed=s,
                                   with_rangefinder=with_rangefinder, params=params)
                hit_count += int(r.hit)
            target = SECTION_11_TARGETS.get(float(d), {}).get(profile.name)
            cells.append(HitCell(
                profile=profile.name,
                range_m=float(d),
                p_hit=p,
                empirical_hit_rate=hit_count / n_runs if n_runs else 0.0,
                target=target,
                passed=(target is not None and p >= target),
            ))
    return cells


def _print_hit_matrix(with_rangefinder: bool, n_runs: int = 50) -> None:
    params = load_params()
    profiles = list(PROFILES.values())
    distances = [20, 30, 40, 50]
    cells = hit_probability_sweep(profiles, distances, params=params,
                                  with_rangefinder=with_rangefinder, n_runs=n_runs)
    tag = "with rangefinder" if with_rangefinder else "without rangefinder (size-only)"
    print(f"\n=== hit-probability matrix ({tag}) — analytic p_hit / empirical / brief §11 ===")
    names = [p.name for p in profiles]
    print("        " + "  ".join(f"{n:>22}" for n in names))
    for d in distances:
        cols = []
        for name in names:
            c = next(x for x in cells if x.profile == name and x.range_m == d)
            tgt = "n/a" if c.target is None else f"{c.target:.0%}"
            mark = "OK " if c.passed else "miss"
            cols.append(f"{c.p_hit:4.0%}/{c.empirical_hit_rate:4.0%}/{tgt:>4} {mark}")
        print(f"  {d:4d}m " + "  ".join(cols))


if __name__ == "__main__":
    _print_hit_matrix(with_rangefinder=True)
    _print_hit_matrix(with_rangefinder=False)
