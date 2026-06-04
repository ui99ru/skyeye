#!/usr/bin/env python3
"""Auto-pick the densest-detection window of a clip, trim it, write a manifest.

For a long clip we don't know where the drone actually flies. This scans the whole
video for the target and trims the best window — no re-download, operates on the
local file.

Pipeline:
  1. ffmpeg makes a cheap low-fps / low-res *proxy* of the whole clip (fast to scan).
  2. MOG2 (ego-motion stabilized) scores each proxy frame by the largest plausible
     drone blob (a compact, sky-region detection).
  3. The window of ``--window`` seconds with the highest summed score is chosen.
  4. ffmpeg trims that window out of the *original* (full quality, <=720p, no audio).
  5. A sidecar manifest (wingspan/FOV/tilt) is written next to the trimmed clip.

    python scripts/autoscan_trim.py data/video/static1.mp4 --name static1 \
        --outdir data/video/prepared --wingspan 1.4 --fov 66 --tilt 5 --window 8

If no target is found the best (weak) window is still trimmed, and the manifest
notes flag it low-confidence — the assessor's detection quality is the final judge.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root for `skyeye`

import shutil

from skyeye.core.detector import MOG2Detector
from skyeye.swifts.stabilize import StabilizedSource
from skyeye.swifts.video_source import VideoFileSource

PROXY_FPS = 4.0
PROXY_HEIGHT = 360


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            sys.exit("ffmpeg not found (put it on PATH or pip install imageio-ffmpeg)")
    return exe


def _make_proxy(src: Path, dst: Path) -> None:
    cmd = [_ffmpeg(), "-y", "-i", str(src),
           "-vf", f"scale=-2:{PROXY_HEIGHT},fps={PROXY_FPS}",
           "-an", "-c:v", "libx264", "-preset", "ultrafast", str(dst)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _score_frame(detections, width: int, height: int) -> float:
    """Largest plausible-drone blob area (px), else 0.

    Plausible = not tiny noise, not the whole frame, and centred above the ground
    line (drones fly against sky); this rejects ground clutter and full-frame
    lighting changes that MOG2 throws up.
    """
    frame_area = width * height
    best = 0.0
    for d in detections:
        x, y, w, h = d.bbox
        area = w * h
        if area < 25:                       # noise floor (~5x5 px on the 360p proxy)
            continue
        if area > 0.4 * frame_area:         # whole-frame motion, not a target
            continue
        cy = y + h / 2.0
        if cy > 0.85 * height:              # down in the ground clutter
            continue
        best = max(best, area)
    return best


def _scan(proxy: Path, *, stabilize: bool) -> tuple[list[float], float]:
    """Per-proxy-frame drone score and the proxy fps."""
    detector = MOG2Detector()
    inner = VideoFileSource(proxy)
    src = StabilizedSource(inner) if stabilize else inner
    scores: list[float] = []
    with src as s:
        for frame in s.frames():
            scores.append(_score_frame(detector.detect(frame), frame.width, frame.height))
    return scores, getattr(src, "fps", PROXY_FPS)


def _best_window(scores: list[float], fps: float, window_s: float) -> tuple[float, float, float]:
    """Sliding-window argmax over the score series -> (start_s, mean_score, peak)."""
    win = max(1, int(round(window_s * fps)))
    if len(scores) <= win:
        return 0.0, (sum(scores) / len(scores) if scores else 0.0), (max(scores) if scores else 0.0)
    # prefix sums for O(n) sliding sum
    pre = [0.0]
    for s in scores:
        pre.append(pre[-1] + s)
    best_i, best_sum = 0, -1.0
    for i in range(0, len(scores) - win + 1):
        wsum = pre[i + win] - pre[i]
        if wsum > best_sum:
            best_sum, best_i = wsum, i
    peak = max(scores[best_i:best_i + win])
    return best_i / fps, best_sum / win, peak


def _trim(src: Path, out: Path, start_s: float, window_s: float, height: int) -> None:
    cmd = [_ffmpeg(), "-y", "-ss", f"{start_s:.2f}", "-t", f"{window_s:.2f}", "-i", str(src),
           "-vf", f"scale=-2:{height}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(out)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="local video file (the full, untrimmed clip)")
    ap.add_argument("--name", required=True, help="output basename")
    ap.add_argument("--outdir", required=True, help="output directory for trimmed clip + manifest")
    ap.add_argument("--wingspan", type=float, required=True)
    ap.add_argument("--fov", type=float, default=66.0)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--window", type=float, default=8.0, help="trim length, seconds")
    ap.add_argument("--height", type=int, default=720, help="output height px")
    ap.add_argument("--no-stabilize-scan", action="store_true",
                    help="scan without ego-motion stabilization (faster, static cams)")
    ap.add_argument("--license", default="")
    ap.add_argument("--source-url", default="", help="provenance URL for the manifest")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    src = Path(args.source)
    if not src.exists():
        sys.exit(f"no such file: {src}")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_mp4 = outdir / f"{args.name}.mp4"
    out_json = outdir / f"{args.name}.json"

    with tempfile.TemporaryDirectory() as td:
        proxy = Path(td) / "proxy.mp4"
        print(f"{args.name}: building proxy ({PROXY_HEIGHT}p @ {PROXY_FPS} fps)…")
        _make_proxy(src, proxy)
        print(f"{args.name}: scanning for the target…")
        scores, fps = _scan(proxy, stabilize=not args.no_stabilize_scan)
        start_s, mean_score, peak = _best_window(scores, fps, args.window)
        weak = peak < 40.0  # nothing convincing on the proxy
        print(f"{args.name}: window start {start_s:.1f}s +{args.window:.0f}s  "
              f"(mean score {mean_score:.0f}, peak {peak:.0f}px"
              f"{' — WEAK, likely no clear target' if weak else ''})")
        _trim(src, out_mp4, start_s, args.window, args.height)

    note = args.notes
    if weak:
        note = (note + " | " if note else "") + \
            "auto-scan found no strong target — detection may be poor (clip may be unusable)"
    out_json.write_text(json.dumps({
        "wingspan_m": args.wingspan,
        "hfov_deg": args.fov,
        "cam_tilt_deg": args.tilt,
        "license": args.license,
        "source": args.source_url,
        "notes": note,
        "trim_start_s": round(start_s, 2),
        "trim_window_s": args.window,
        "autoscan_peak_px": round(peak, 1),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_mp4}\n  wrote {out_json}")


if __name__ == "__main__":
    main()
