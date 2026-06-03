"""Compare SkyEye tracker vs Norfair on the SAME detections (bench).

Both CSVs are in the common ``frame_idx,track_id,cx,cy`` format (ours from
``export_detections``, Norfair from ``norfair_run``). Because both trackers ran
on the identical MOG2 detections, this isolates the tracker/association layer.

    python -m bench.run_norfair_comparison <ours_tracks.csv> <norfair_tracks.csv>
"""

from __future__ import annotations

import sys

from bench.compare import compare, load_simple_tracks


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python -m bench.run_norfair_comparison <ours.csv> <norfair.csv>")
        raise SystemExit(2)
    ours = load_simple_tracks(sys.argv[1])
    ref = load_simple_tracks(sys.argv[2])
    metrics = compare(ours, ref, max_match_dist=15.0)
    print("SkyEye vs Norfair (same detections):")
    for k, v in metrics.items():
        print(f"  {k:18s} {v}")


if __name__ == "__main__":
    main()
