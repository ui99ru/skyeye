"""Branch C entry point — assess paintball-interception feasibility over video.

    python main_assess.py                                  # render a demo clip + assess
    python main_assess.py clip.mp4 --wingspan 1.0 --fov 60 --tilt 5 --out runs/assess

Detects + tracks the drone, estimates range from apparent size, solves the
ballistic intercept, scores single-shot P(hit), runs the fail-safe fire-control
machine, and writes an annotated video + telemetry + JSON summary.

With no video argument it renders a faithful static-camera sky clip first (a real
tripod clip is the drop-in replacement): general video hosts are blocked in this
sandbox and real drone clips are usually moving-camera, which breaks background
subtraction — so the demo input is synthesised under the same conditions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from skyeye.firing.video_assess import assess_video
from skyeye.simulation.render_clip import render_drone_clip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", nargs="?", help="video file (omit to render a demo clip)")
    ap.add_argument("--wingspan", type=float, default=None, help="drone wingspan, metres")
    ap.add_argument("--fov", type=float, default=66.0, help="horizontal FOV, degrees")
    ap.add_argument("--tilt", type=float, default=0.0, help="camera elevation, degrees")
    ap.add_argument("--out", default="runs/assess", help="output directory")
    args = ap.parse_args()

    if args.video:
        wingspan = args.wingspan if args.wingspan is not None else 0.85
        summary = assess_video(args.video, args.out, wingspan_m=wingspan,
                               hfov_deg=args.fov, cam_tilt_deg=args.tilt)
    else:
        meta = render_drone_clip(Path(args.out) / "demo_drone.mp4")
        print(f"rendered demo clip {meta.path} (wingspan {meta.wingspan_m} m, "
              f"cam tilt {meta.cam_tilt_deg:.1f}°)")
        summary = assess_video(meta.path, args.out, wingspan_m=meta.wingspan_m,
                               hfov_deg=meta.hfov_deg, cam_tilt_deg=meta.cam_tilt_deg)

    print(f"\nannotated video : {Path(args.out) / 'annotated.mp4'}")
    print(f"telemetry       : {Path(args.out) / 'assess.csv'} (+ _meta.json)")
    print(f"summary         : {Path(args.out) / 'assess.json'}")
    print(f"\ndetected {summary.detected_frames}/{summary.frames} frames, "
          f"min range ~{summary.min_range_m} m, shots {summary.shots}, "
          f"sampled hits {summary.hits_sampled}")
    print(f"mean P(hit): size-based {summary.mean_p_hit:.1%}  vs  "
          f"with rangefinder {summary.mean_p_hit_with_rangefinder:.1%}")
    print(summary.note)


if __name__ == "__main__":
    main()
