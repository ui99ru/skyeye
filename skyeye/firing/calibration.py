"""Weapon calibration — systematic offset + dispersion per range (brief §8).

Before any engagement the marker is fired in groups at known distances; each group
yields a *systematic* offset (the mean impact relative to the aim point — a fixed
bias fed into :func:`skyeye.firing.ballistics.aim_correction`) and a *dispersion*
sigma (the spread, which sets the smallest target that can be hit at all). This
module turns recorded shot groups into a :class:`CalibrationModel` that the
ballistics and error-budget code interpolate over range.

Pure math (numbers in, numbers out); the actual shot data comes from hardware
iteration H9. Until then the journal placeholders (``*_at_30m``) seed a model via
:func:`linear_model`.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationModel:
    """Per-distance systematic offset (m) and dispersion sigma (m).

    Values are sampled at the calibration ``distances_m`` and linearly
    interpolated (clamped to the ends) for any range in between.
    """

    distances_m: tuple[float, ...]
    offset_m: tuple[float, ...]
    sigma_m: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.distances_m)
        if n == 0:
            raise ValueError("calibration needs at least one distance")
        if not (len(self.offset_m) == len(self.sigma_m) == n):
            raise ValueError("distances/offset/sigma must be the same length")
        if list(self.distances_m) != sorted(self.distances_m):
            raise ValueError("distances_m must be ascending")

    def offset_at(self, range_m: float) -> float:
        return self._interp(range_m, self.offset_m)

    def sigma_at(self, range_m: float) -> float:
        return self._interp(range_m, self.sigma_m)

    def _interp(self, range_m: float, values: tuple[float, ...]) -> float:
        ds = self.distances_m
        if len(ds) == 1:
            return float(values[0])
        # pick the bracketing segment, extrapolating with its slope past either end
        if range_m <= ds[0]:
            i = 1
        elif range_m >= ds[-1]:
            i = len(ds) - 1
        else:
            i = bisect_left(ds, range_m)
        lo, hi = ds[i - 1], ds[i]
        frac = (range_m - lo) / (hi - lo)
        return float(values[i - 1] + frac * (values[i] - values[i - 1]))


def fit_calibration(shots: dict[float, np.ndarray]) -> CalibrationModel:
    """Fit a model from recorded shot groups (brief §8, step 4).

    ``shots`` maps each calibration distance to an ``(n, 2)`` array of impact
    points relative to the aim point (metres). The systematic offset is the mean
    radial miss and the dispersion sigma is the RMS spread of that group.
    """
    if not shots:
        raise ValueError("no shot groups supplied")
    distances = tuple(sorted(shots))
    offsets: list[float] = []
    sigmas: list[float] = []
    for d in distances:
        pts = np.asarray(shots[d], dtype=float).reshape(-1, 2)
        mean = pts.mean(axis=0)
        offsets.append(float(np.linalg.norm(mean)))                 # systematic = |mean miss|
        sigmas.append(float(np.sqrt(np.mean(np.sum((pts - mean) ** 2, axis=1)))))  # RMS spread
    return CalibrationModel(distances, tuple(offsets), tuple(sigmas))


def linear_model(
    *,
    offset_m_at_30m: float,
    sigma_m_at_30m: float,
    ref_range_m: float = 30.0,
) -> CalibrationModel:
    """A two-point model linear through the origin (offset/sigma grow with range).

    Seeds the engagement sim from the journal placeholders before real shot data
    exists; §8 notes the dependence is close to linear over the working envelope.
    """
    return CalibrationModel(
        distances_m=(0.0, ref_range_m),
        offset_m=(0.0, offset_m_at_30m),
        sigma_m=(0.0, sigma_m_at_30m),
    )
