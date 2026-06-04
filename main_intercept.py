"""Branch C entry point — render the intercept cinematic.

    python main_intercept.py                      # rangefinder on: a burst downs the drone
    python main_intercept.py --no-rangefinder     # size-only: the same burst whiffs
    python main_intercept.py --seed 7 --out runs/intercept.mp4

A fixed-wing drone flies in, the turret tracks it and fires a paintball burst, and
the drone is downed when a ball connects. Every ball's hit/miss is sampled from the
real §7 error model (not scripted); the kill emerges from the burst. It's a
schematic 2-D visualization for research/peace-of-mind, not a claim a real turret
works — and it shows *why* the rangefinder matters: turn it off and the burst
misses.
"""

from __future__ import annotations

import argparse

from skyeye.firing.cinematic import render_intercept


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/intercept.mp4")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--no-rangefinder", action="store_true",
                    help="size-only range (the bottleneck) — the burst usually misses")
    ap.add_argument("--wingspan", type=float, default=1.2, help="drone wingspan, m")
    ap.add_argument("--fov", type=float, default=66.0, help="camera horizontal FOV, deg")
    args = ap.parse_args()

    r = render_intercept(out_path=args.out, seed=args.seed, wingspan_m=args.wingspan,
                         hfov_deg=args.fov, with_rangefinder=not args.no_rangefinder)
    print(f"wrote {r.out_path}: {r.frames} frames, {r.shots} balls, "
          f"hit={r.hit}" + (f" (ball {r.hit_shot}, range {r.range_at_hit_m} m)" if r.hit else ""))
    print(r.note)


if __name__ == "__main__":
    main()
