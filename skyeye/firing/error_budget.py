"""System error budget and single-shot hit probability (brief §7, §11).

Pure math. The total aiming error is the root-sum-of-squares of independent terms
(brief §7); the single-shot hit probability follows from a 2-D circular Gaussian
miss against a target of effective radius (the Rayleigh / CEP form). This is the
engine behind the hit-probability matrix in ``skyeye.firing.engagement``.

The dominant lever is range knowledge: with a rangefinder the range term shrinks
(``range_error_pct`` ≈ 5 %), without it the size-only estimate is ±20-40 %
(``no_rangefinder_error_pct``) and the budget blows past the target size — exactly
the brief's "2-4 m without / 0.8-1.5 m with" split.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass
from math import exp, radians, tan

import numpy as np

from skyeye.core.geometry import CameraModel
from skyeye.firing.ballistics import BallisticsParams
from skyeye.simulation.target_sim import TargetProfile


@dataclass(frozen=True)
class ErrorSources:
    """Independent 1-sigma error contributions, all in metres at the target."""

    centroid_m: float       # detector centroid jitter projected to the target plane
    range_pos_m: float      # range error -> radial position error (range_err% * range)
    kalman_pred_m: float    # Kalman extrapolation error
    gimbal_point_m: float   # mount pointing error
    dispersion_m: float     # marker dispersion (calibration sigma)
    wind_m: float           # uncorrected wind drift


def rss(sources: ErrorSources) -> float:
    """Root-sum-of-squares of the independent terms (brief §7)."""
    return float(np.sqrt(sum(v * v for v in astuple(sources))))


def _camera(params) -> CameraModel:
    return CameraModel.from_fov(
        width=int(params.value("camera_width_px")),
        height=int(params.value("camera_height_px")),
        hfov_deg=float(params.value("camera_fov_deg")),
    )


def build_error_sources(
    range_m: float,
    bp: BallisticsParams,
    *,
    params,
    with_rangefinder: bool = True,
) -> ErrorSources:
    """Map the brief §7 table to metres at a given range.

    Profile-independent: range error shows up as a radial position error (brief §7
    "range error -> 1.5-3 m"), not a velocity/lead term, so target speed does not
    enter the budget; the wingspan sizes the target downstream in
    :func:`hit_probability`.
    """
    cam = _camera(params)
    centroid_px = float(params.value("detection_centroid_px"))
    range_pct = (float(params.value("range_error_pct")) if with_rangefinder
                 else float(params.value("no_rangefinder_error_pct")))
    disp_30 = float(params.value("dispersion_sigma_m_at_30m"))

    return ErrorSources(
        centroid_m=centroid_px / cam.fx * range_m,
        range_pos_m=range_pct / 100.0 * range_m,
        kalman_pred_m=float(params.value("kalman_pred_sigma_m")),
        gimbal_point_m=tan(radians(float(params.value("gimbal_point_sigma_deg")))) * range_m,
        dispersion_m=disp_30 * range_m / 30.0,
        wind_m=float(params.value("wind_sigma_m")),
    )


def p_hit(sigma_m: float, target_eff_size_m: float) -> float:
    """Hit probability for a circular-Gaussian miss vs a target of radius ``r``.

    ``P = 1 - exp(-r^2 / (2 sigma^2))`` (Rayleigh CDF at ``r``). Zero spread is a
    certain hit; the probability falls monotonically as sigma grows.
    """
    if sigma_m <= 0.0:
        return 1.0
    return 1.0 - exp(-(target_eff_size_m ** 2) / (2.0 * sigma_m ** 2))


def hit_probability(
    range_m: float,
    profile: TargetProfile,
    bp: BallisticsParams,
    *,
    params,
    with_rangefinder: bool = True,
) -> float:
    """Single-shot hit probability: error budget -> RSS -> Rayleigh hit model."""
    sigma = rss(build_error_sources(range_m, bp, params=params,
                                    with_rangefinder=with_rangefinder))
    r_eff = float(params.value("target_eff_size_factor")) * profile.wingspan_m
    return p_hit(sigma, r_eff)
