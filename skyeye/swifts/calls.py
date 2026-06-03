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
    prominence: float = 6.0,
    nperseg: int = 2048,
    noverlap: int = 1024,
) -> CallActivity:
    """Transient call detection by band-energy prominence.

    Swift screams are short, loud excursions in the ~4-9 kHz band over an
    otherwise broadband-but-steady background (wind, ambient). A frame is "in a
    call" when its band energy rises ``prominence`` robust-deviations
    (median + k * MAD) above the clip's own band-energy baseline. This works on
    real recordings, where a fraction-of-total-energy test fails (the band is
    rarely a big share of total energy even mid-scream) and a continuous tone
    correctly reads as *no call* (no transient). Onsets are rising edges.
    """
    f, t, sxx = spectrogram(x, sr, nperseg=nperseg, noverlap=noverlap)
    band = (f >= lo_hz) & (f <= hi_hz)
    e_band = sxx[band, :].sum(axis=0)

    median = float(np.median(e_band)) if e_band.size else 0.0
    mad = float(np.median(np.abs(e_band - median))) + 1e-12
    score = (e_band - median) / mad  # robust z-score of the band energy
    call_event = (score > prominence).astype(int)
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
