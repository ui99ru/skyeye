"""Spectrogram and band-energy over time (change-order v2, C7).

Thin wrappers over ``scipy.signal`` so the call detector and the audiovisual
fusion share one definition of the time-frequency transform and the energy in
the swift-call band.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def spectrogram(x: np.ndarray, sr: int, *, nperseg: int = 1024, noverlap: int = 512):
    """Power spectrogram. Returns ``(freqs_hz, times_s, Sxx)``."""
    f, t, sxx = signal.spectrogram(np.asarray(x, float), fs=sr, nperseg=nperseg,
                                   noverlap=noverlap, scaling="spectrum")
    return f, t, sxx


def band_energy(
    x: np.ndarray,
    sr: int,
    *,
    lo_hz: float = 4000.0,
    hi_hz: float = 9000.0,
    nperseg: int = 1024,
    noverlap: int = 512,
):
    """Energy inside ``[lo_hz, hi_hz]`` per spectrogram frame.

    Returns ``(t_ms, energy)`` aligned to the spectrogram time bins.
    """
    f, t, sxx = spectrogram(x, sr, nperseg=nperseg, noverlap=noverlap)
    band = (f >= lo_hz) & (f <= hi_hz)
    energy = sxx[band, :].sum(axis=0)
    return t * 1000.0, energy
