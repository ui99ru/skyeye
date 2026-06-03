"""Audiovisual report for a swift clip (change-order v2, branch B).

Turns the fused flight + call series (``swifts.audiovisual``) into one
shareable figure: flock density, mean flight speed, and call-band activity on a
shared time axis — the screaming-party at a glance, with the flight<->call
correlation in the title.

Matplotlib runs headless (Agg backend); importing this module pulls matplotlib
(install via the ``report`` extra). The core/branch pipeline does not depend on
it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from skyeye.swifts.audiovisual import FusedSeries  # noqa: E402


def plot_fusion(fused: FusedSeries, out_path: str | Path, *, title: str = "swift clip",
                corr: float | None = None) -> Path:
    """Write a 3-panel timeline PNG: flock count, mean speed, call activity."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_s = fused.t_ms / 1000.0

    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    head = title if corr is None else f"{title}  (call↔speed corr = {corr:+.2f})"
    fig.suptitle(head, fontsize=13)

    axes[0].plot(t_s, fused.n_tracks, color="tab:blue", lw=1.0)
    axes[0].set_ylabel("flock\n(tracks)")
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_s, fused.mean_speed, color="tab:green", lw=1.0)
    axes[1].set_ylabel("mean speed\n(px/s)")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t_s, fused.band_energy, color="tab:red", lw=1.0)
    axes[2].set_ylabel("call band\n(4-9 kHz)")
    axes[2].set_xlabel("time (s)")
    axes[2].grid(alpha=0.3)
    # shade frames flagged as an active call
    axes[2].fill_between(t_s, 0, fused.band_energy, where=fused.call_event.astype(bool),
                         color="tab:red", alpha=0.25, step="mid")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def report_clip(video_path: str | Path, out_path: str | Path | None = None,
                *, work_dir: str | Path | None = None) -> Path:
    """Analyse a clip end-to-end (tuned detector) and write the report figure."""
    from skyeye.core.detector import MOG2Detector
    from skyeye.core.tracker import MultiObjectTracker
    from skyeye.swifts.audiovisual import analyze_clip

    video_path = Path(video_path)
    out_path = Path(out_path) if out_path else video_path.with_suffix(".report.png")
    detector = MOG2Detector(min_area=8.0, max_detections=60)
    tracker = MultiObjectTracker(max_distance=60, min_hits=3, max_age=10)
    fused, corr = analyze_clip(video_path, work_dir=work_dir,
                               detector=detector, tracker=tracker)
    return plot_fusion(fused, out_path, title=video_path.stem, corr=corr)


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m skyeye.swifts.report <video> [out.png]")
        raise SystemExit(2)
    out = report_clip(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None,
                      work_dir="runs")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
