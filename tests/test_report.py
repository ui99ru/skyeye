"""Audiovisual report figure (change-order v2, branch B)."""

import numpy as np

from skyeye.swifts.audiovisual import FusedSeries
from skyeye.swifts.report import plot_fusion


def _fused(n=120):
    t_ms = np.arange(n) * 1000.0 / 30.0
    return FusedSeries(
        t_ms=t_ms,
        n_tracks=(5 + 3 * np.sin(2 * np.pi * np.arange(n) / n)).round(),
        mean_speed=300 + 100 * np.sin(2 * np.pi * np.arange(n) / n),
        band_energy=np.abs(np.sin(2 * np.pi * np.arange(n) / 20)),
        call_event=(np.sin(2 * np.pi * np.arange(n) / 20) > 0.5).astype(int),
    )


def test_plot_fusion_writes_png(tmp_path):
    out = plot_fusion(_fused(), tmp_path / "report.png", title="test", corr=0.42)
    assert out.exists()
    assert out.stat().st_size > 1000          # a real PNG, not empty


def test_plot_fusion_handles_no_calls(tmp_path):
    f = _fused()
    f.call_event[:] = 0                        # no active calls -> no shading, no crash
    out = plot_fusion(f, tmp_path / "r2.png", title="quiet")
    assert out.exists()
