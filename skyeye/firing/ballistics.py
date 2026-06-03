"""Projectile ballistics and the intercept solve (branch C; brief §2.2, §12.3).

Pure physics: numbers in, numbers out, no I/O or loop — the same decoupled style
as ``skyeye.analysis``. Three pieces:

* :func:`time_of_flight` — how long the paintball takes to reach a range.
* :func:`gravity_drop_m` / :func:`aim_correction` — how much higher than the
  geometric line of sight to aim so the ball arrives on target.
* :func:`solve_intercept` — *where* to aim a moving target: the ball and the
  target meet in the future, and the meeting point depends on the flight time,
  which depends on the range to that point — a small fixed-point solve.

**Ballistics anchor.** The brief's measured time-of-flight table (20 m→0.23 s,
30 m→0.345 s, 40 m→0.46 s) is consistent, to within 0.02 s, with a *constant*
effective velocity of ~87 m/s. So we model horizontal flight as ``range / v`` and
treat ``muzzle_velocity_mps`` as that effective average (drag folded in, not a
separate term — over ≤40 m it is below the table's resolution). Gravity acts only
as a vertical drop over the flight time.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2
from typing import TYPE_CHECKING

import numpy as np

from skyeye.core.geometry import angles_to_world, world_to_angles

if TYPE_CHECKING:
    from skyeye.firing.calibration import CalibrationModel


@dataclass(frozen=True)
class BallisticsParams:
    """Projectile parameters (brief §2.2, §12.3)."""

    muzzle_velocity_mps: float = 87.0   # effective average that reproduces the brief TOF table
    ball_mass_g: float = 3.0
    ball_diameter_mm: float = 17.3
    trigger_delay_s: float = 0.035      # constant solenoid/trigger lag, fired this early
    gravity_mps2: float = 9.81

    @classmethod
    def from_params(cls, params) -> BallisticsParams:
        """Build from the parameter journal (``skyeye.params``)."""
        return cls(
            muzzle_velocity_mps=float(params.value("muzzle_velocity_mps")),
            ball_mass_g=float(params.value("ball_mass_g")),
            ball_diameter_mm=float(params.value("ball_diameter_mm")),
            trigger_delay_s=float(params.value("trigger_delay_s")),
        )


def time_of_flight(range_m: float, bp: BallisticsParams) -> float:
    """Seconds for the ball to travel ``range_m`` (constant effective velocity)."""
    if bp.muzzle_velocity_mps <= 0.0:
        raise ValueError("muzzle_velocity_mps must be positive")
    return float(range_m) / bp.muzzle_velocity_mps


def gravity_drop_m(tof_s: float, bp: BallisticsParams) -> float:
    """Vertical drop ``0.5 g t^2`` over the flight time."""
    return 0.5 * bp.gravity_mps2 * float(tof_s) ** 2


def aim_correction(
    target_world: np.ndarray,
    bp: BallisticsParams,
    calib: CalibrationModel | None = None,
) -> tuple[float, float]:
    """Angular ``(d_pan, d_tilt)`` to add to the geometric aim at ``target_world``.

    Raises the barrel to compensate the gravity drop over the flight to that range
    plus any measured systematic offset from calibration. Pan is unaffected: in the
    level-flight model the systematic is an elevation bias.
    """
    _, _, rng = world_to_angles(target_world)
    if rng <= 0.0:
        return 0.0, 0.0
    tof = time_of_flight(rng, bp)
    drop = gravity_drop_m(tof, bp)
    systematic = calib.offset_at(rng) if calib is not None else 0.0
    d_tilt = atan2(drop + systematic, rng)
    return 0.0, d_tilt


@dataclass(frozen=True)
class InterceptSolution:
    """Result of :func:`solve_intercept`."""

    aim_point_world: np.ndarray      # where to point (ENU): intercept + drop/offset compensation
    fire_time_s: float               # absolute time the trigger command must be issued
    tof_s: float                     # projectile flight time to the intercept
    intercept_point_world: np.ndarray  # where ball and target coincide (ENU)
    converged: bool


def solve_intercept(
    predictor,
    now_s: float,
    bp: BallisticsParams,
    calib: CalibrationModel | None = None,
    *,
    latency_s: float,
    max_iter: int = 8,
    tol_m: float = 0.05,
) -> InterceptSolution:
    """Solve where/when to fire at a moving target.

    ``predictor`` is anything exposing ``predict_position(dt_ahead) -> ENU`` (a
    ``TargetKalman``/``IMMFilter`` or the world-frame estimator's filter). The
    target keeps moving during the chain latency, the constant trigger delay, and
    the projectile flight; the flight time depends on the range to the meeting
    point, so we iterate range ↔ flight-time to a fixed point.
    """
    t_cmd = latency_s + bp.trigger_delay_s          # the ball leaves the barrel this far ahead
    point = np.asarray(predictor.predict_position(t_cmd), dtype=float)
    rng = float(np.linalg.norm(point))
    tof = time_of_flight(rng, bp)

    converged = False
    for _ in range(max_iter):
        point = np.asarray(predictor.predict_position(t_cmd + tof), dtype=float)
        rng_new = float(np.linalg.norm(point))
        tof_new = time_of_flight(rng_new, bp)
        if abs(rng_new - rng) < tol_m:
            converged = True
            rng, tof = rng_new, tof_new
            break
        rng, tof = rng_new, tof_new

    pan, tilt, _ = world_to_angles(point)
    d_pan, d_tilt = aim_correction(point, bp, calib)
    aim_point = angles_to_world(pan + d_pan, tilt + d_tilt, rng)

    return InterceptSolution(
        aim_point_world=aim_point,
        fire_time_s=now_s + t_cmd,
        tof_s=tof,
        intercept_point_world=point,
        converged=converged,
    )
