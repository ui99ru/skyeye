"""Swift call detection (change-order v2, C7).

Swift screams sit roughly in the ~4-9 kHz band. We track the energy in that
band over time and flag calls as sustained excursions above a noise-relative
threshold. This is the activity line — *how much* calling, and when — which is
the role BirdNET does not fill (it does species ID; we do per-clip activity and
scream counting). Designed to be paired with track metrics in audiovisual.py.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skyeye.swifts.spectro import spectrogram

# Audio CSV columns (change-order v2 section 6, branch B).
AUDIO_COLUMNS = ["t_ms", "band_energy_4_9khz", "call_event"]


@dataclass
class CallActivity:
    """Per-frame call-band activity over a clip."""

    t_ms: np.ndarray            # spectrogram frame times (ms)
    energy: np.ndarray          # energy in the 4-9 kHz band
    call_event: np.ndarray      # bool/int per frame: inside a detected call
    onsets_ms: np.ndarray       # rising-edge times of calls


def detect_calls(
    x: np.ndarray,
    sr: int,
    *,
    lo_hz: float = 4000.0,
    hi_hz: float = 9000.0,
    threshold_ratio: float = 0.25,
    band_fraction_min: float = 0.3,
    min_floor: float = 1e-12,
) -> CallActivity:
    """Band-energy call detection.

    A frame is "in a call" when its 4-9 kHz energy both (a) exceeds
    ``threshold_ratio`` of the clip's peak band energy, and (b) makes up at least
    ``band_fraction_min`` of that frame's total spectral energy. The second test
    rejects out-of-band signals (e.g. wind, low-frequency hum) that are loud but
    not in the call band. Onsets are rising edges.
    """
    f, t, sxx = spectrogram(x, sr)
    band = (f >= lo_hz) & (f <= hi_hz)
    e_band = sxx[band, :].sum(axis=0)
    e_total = sxx.sum(axis=0) + 1e-20
    fraction = e_band / e_total

    peak = float(e_band.max()) if e_band.size else 0.0
    threshold = max(threshold_ratio * peak, min_floor)
    call_event = ((e_band > threshold) & (fraction > band_fraction_min)).astype(int)
    rising = np.where(np.diff(call_event, prepend=0) == 1)[0]
    return CallActivity(t_ms=t * 1000.0, energy=e_band, call_event=call_event,
                        onsets_ms=t[rising] * 1000.0)


def write_audio_csv(path: str | Path, activity: CallActivity) -> Path:
    """Write the branch-B audio CSV: t_ms, band_energy_4_9khz, call_event."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(AUDIO_COLUMNS)
        for t, e, c in zip(activity.t_ms, activity.energy, activity.call_event, strict=True):
            w.writerow([t, e, int(c)])
    return path
