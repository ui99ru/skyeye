"""Branch C entry point — assess paintball-interception feasibility over video.

    python main_assess.py                                  # render a demo clip + assess
    python main_assess.py clip.mp4 --wingspan 1.0 --fov 60 --tilt 5 --out runs/assess
    python main_assess.py clip.mp4 --stabilize --center    # ego-motion stabilize + gimbal view

Detects + tracks the drone, estimates range from apparent size, solves the
ballistic intercept, scores single-shot P(hit), runs the fail-safe fire-control
machine, and writes an annotated video + telemetry + JSON summary. ``--stabilize``
compensates camera shake/pan (so shaky or follow-the-drone footage works), and
``--center`` also writes a virtual-gimbal view holding the drone centred.

A clip's wingspan/FOV/elevation are read from a sibling JSON manifest
(``clip.json``) when present; CLI flags override. With no video argument a faithful
static-camera sky clip is rendered first (drop-in for a real tripod clip): general
video hosts are blocked in this sandbox and real drone clips are usually
moving-camera — use ``--stabilize`` on those.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from skyeye.firing.samples import (
    DEFAULT_CAM_TILT_DEG,
    DEFAULT_HFOV_DEG,
    DEFAULT_WINGSPAN_M,
    load_manifest,
)
from skyeye.firing.video_assess import assess_video
from skyeye.simulation.render_clip import render_drone_clip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", nargs="?", help="video file (omit to render a demo clip)")
    ap.add_argument("--wingspan", type=float, default=None, help="drone wingspan, metres")
    ap.add_argument("--fov", type=float, default=None, help="horizontal FOV, degrees")
    ap.add_argument("--tilt", type=float, default=None, help="camera elevation, degrees")
    ap.add_argument("--stabilize", action="store_true", help="compensate camera ego-motion")
    ap.add_argument("--center", action="store_true", help="also write a virtual-gimbal view")
    ap.add_argument("--out", default="runs/assess", help="output directory")
    args = ap.parse_args()

    if args.video:
        video = args.video
        man = load_manifest(video)
        wingspan = _pick(args.wingspan, man and man.wingspan_m, DEFAULT_WINGSPAN_M)
        fov = _pick(args.fov, man and man.hfov_deg, DEFAULT_HFOV_DEG)
        tilt = _pick(args.tilt, man and man.cam_tilt_deg, DEFAULT_CAM_TILT_DEG)
        if man is not None:
            print(f"using manifest {man.source or '(local)'}: wingspan {wingspan} m, "
                  f"FOV {fov}°, tilt {tilt}°")
    else:
        meta = render_drone_clip(Path(args.out) / "demo_drone.mp4")
        print(f"rendered demo clip {meta.path} (wingspan {meta.wingspan_m} m, "
              f"cam tilt {meta.cam_tilt_deg:.1f}°)")
        video, wingspan, fov, tilt = meta.path, meta.wingspan_m, meta.hfov_deg, meta.cam_tilt_deg

    summary = assess_video(video, args.out, wingspan_m=wingspan, hfov_deg=fov,
                           cam_tilt_deg=tilt, stabilize=args.stabilize, center=args.center)

    out = Path(args.out)
    print(f"\nannotated video : {out / 'annotated.mp4'}")
    if args.center:
        print(f"centered view   : {out / 'centered.mp4'}")
    print(f"telemetry       : {out / 'assess.csv'} (+ _meta.json)")
    print(f"summary         : {out / 'assess.json'}")
    print(f"\ndetected {summary.detected_frames}/{summary.frames} frames "
          f"(stabilize={summary.stabilized}), min range ~{summary.min_range_m} m, "
          f"shots {summary.shots}, sampled hits {summary.hits_sampled}")
    print(f"mean P(hit): size-based {summary.mean_p_hit:.1%}  vs  "
          f"with rangefinder {summary.mean_p_hit_with_rangefinder:.1%}")
    if summary.range_band_m is not None:
        rlo, rhi = summary.range_band_m
        plo, phi = summary.p_hit_band
        print(f"prior-ambiguity band (closest approach): range {rlo}-{rhi} m, "
              f"P(hit) {plo:.1%}-{phi:.1%}  "
              f"— wingspan/FOV unknown, so range is a band not a number")
    print(summary.note)


def _pick(cli, manifest, default):
    """CLI flag wins, then the manifest value, then the hardcoded default."""
    if cli is not None:
        return cli
    if manifest is not None:
        return manifest
    return default


if __name__ == "__main__":
    main()
