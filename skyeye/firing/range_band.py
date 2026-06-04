"""Honest range / P(hit) band from a sweep of size + FOV priors (branch C).

Monocular range is ``fx·wingspan/w_px`` with ``fx = (W/2)/tan(hfov/2)``
([video_assess.py][geom]), so for a *fixed* apparent width the range scales as
``wingspan / tan(hfov/2)``.  Wingspan and FOV are priors the pixels cannot reveal
(the project's central finding — see ``video_assess`` docstring), so rather than
emit a false point estimate we report the band swept over a small grid of
plausible priors.  The width of that band *is* the scale ambiguity, made explicit.

[geom]: skyeye/core/geometry.py ``CameraModel.from_fov``
"""

from __future__ import annotations

from math import radians, tan

from skyeye.firing.error_budget import build_error_sources, p_hit, rss

# Plausible priors. Wingspan: FPV/racing quad, small UAV / mid quad, fixed-wing RC.
# HFOV: phone / consumer, DJI-class, action-cam (GoPro/FPV) wide lens.
DEFAULT_WINGSPANS_M = (0.30, 0.85, 1.40)
DEFAULT_HFOVS_DEG = (66.0, 84.0, 120.0)


def scale_range(range_ref_m: float, wingspan_ref_m: float, hfov_ref_deg: float,
                wingspan_m: float, hfov_deg: float) -> float:
    """Range the same apparent width implies under different size/FOV priors.

    ``range = (W/2)/tan(hfov/2) · wingspan / w_px``; W and ``w_px`` cancel between
    the reference and the alternative, leaving a pure multiplicative rescale.
    """
    return range_ref_m * (wingspan_m / wingspan_ref_m) * (
        tan(radians(hfov_ref_deg) / 2.0) / tan(radians(hfov_deg) / 2.0))


def range_phit_band(range_ref_m: float, wingspan_ref_m: float, hfov_ref_deg: float,
                    bp, params, *, wingspans=DEFAULT_WINGSPANS_M,
                    hfovs=DEFAULT_HFOVS_DEG) -> dict:
    """Sweep the prior grid; return the (min, max) range and P(hit) bands.

    ``range_ref_m`` is the point range computed by the assessor at the reference
    priors (typically the closest-approach range). For each prior pair the range
    is rescaled and the size-based P(hit) recomputed (effective target size scales
    with wingspan too), so both bands reflect the same ambiguity consistently.
    """
    eff_factor = float(params.value("target_eff_size_factor"))
    ranges: list[float] = []
    phits: list[float] = []
    for wingspan_m in wingspans:
        for hfov_deg in hfovs:
            r = scale_range(range_ref_m, wingspan_ref_m, hfov_ref_deg, wingspan_m, hfov_deg)
            sigma = rss(build_error_sources(r, bp, params=params, with_rangefinder=False))
            ranges.append(r)
            phits.append(p_hit(sigma, eff_factor * wingspan_m))
    return {
        "range_m": (round(min(ranges), 1), round(max(ranges), 1)),
        "p_hit": (round(min(phits), 3), round(max(phits), 3)),
        "wingspans_m": list(wingspans),
        "hfovs_deg": list(hfovs),
        "n_priors": len(ranges),
    }
