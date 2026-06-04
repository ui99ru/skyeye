#!/usr/bin/env python3
"""Download a clip and prepare it for the video assessor (run locally).

Wraps ``yt-dlp`` (download) + ``ffmpeg`` (trim/downscale) and writes the JSON
manifest the assessor needs, dropping both into ``samples/``:

    python scripts/prepare_clip.py "https://youtu.be/ID" --name flyby \
        --wingspan 1.0 --fov 60 --tilt 5 --start 00:03 --duration 6 --height 720 \
        --license "CC-BY-4.0"

    python main_assess.py samples/flyby.mp4 --stabilize --center

A local file works too (skips the download):

    python scripts/prepare_clip.py myclip.mov --name flyby --wingspan 1.0

This must be run on your own machine — the sandbox blocks YouTube. ``ffmpeg`` comes
from ``imageio-ffmpeg`` (already installed); ``yt-dlp`` is a separate install:
``pip install yt-dlp``.

Licensing: download only clips you may use, and commit to a public repo only those
that are Creative-Commons or your own footage (check each video's license). Keep
clips short (a few seconds, <=720p) and record the source for attribution.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    import shutil
    exe = shutil.which("ffmpeg")
    if not exe:
        sys.exit("ffmpeg not found: pip install imageio-ffmpeg (or put ffmpeg on PATH)")
    return exe


def _is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def _download(url: str, dest_dir: Path, height: int) -> Path:
    """Download the best mp4 up to ``height`` px with yt-dlp."""
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        sys.exit("yt-dlp not installed — run: pip install yt-dlp")
    out_tmpl = str(dest_dir / "src.%(ext)s")
    fmt = f"bestvideo[height<={height}][ext=mp4]+bestaudio/best[height<={height}]"
    cmd = [sys.executable, "-m", "yt_dlp", "-f", fmt, "--merge-output-format", "mp4",
           "-o", out_tmpl, url]
    subprocess.run(cmd, check=True)
    files = list(dest_dir.glob("src.*"))
    if not files:
        sys.exit("download produced no file")
    return files[0]


def _prepare(src: Path, out: Path, *, start: str | None, duration: float | None,
             height: int) -> None:
    """Trim/downscale ``src`` into ``out`` (mp4, h264) with ffmpeg."""
    cmd = [_ffmpeg(), "-y"]
    if start:
        cmd += ["-ss", start]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(src), "-vf", f"scale=-2:{height}", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-an", str(out)]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="YouTube URL or local video file")
    ap.add_argument("--name", required=True, help="output basename (samples/<name>.mp4)")
    ap.add_argument("--wingspan", type=float, required=True, help="drone wingspan, metres")
    ap.add_argument("--fov", type=float, default=66.0, help="camera horizontal FOV, deg")
    ap.add_argument("--tilt", type=float, default=0.0, help="camera elevation, deg")
    ap.add_argument("--start", default=None, help="trim start (e.g. 00:03)")
    ap.add_argument("--duration", type=float, default=None, help="trim seconds (e.g. 6)")
    ap.add_argument("--height", type=int, default=720, help="downscale height px")
    ap.add_argument("--outdir", default=None,
                    help="output directory (default: samples/)")
    ap.add_argument("--license", default="", help="clip license (for the manifest)")
    ap.add_argument("--notes", default="", help="free-text notes")
    args = ap.parse_args()

    outdir = Path(args.outdir).resolve() if args.outdir else SAMPLES
    outdir.mkdir(parents=True, exist_ok=True)
    out_mp4 = outdir / f"{args.name}.mp4"
    out_json = outdir / f"{args.name}.json"

    with tempfile.TemporaryDirectory() as td:
        src = _download(args.source, Path(td), args.height) if _is_url(args.source) \
            else Path(args.source)
        _prepare(src, out_mp4, start=args.start, duration=args.duration, height=args.height)

    out_json.write_text(json.dumps({
        "wingspan_m": args.wingspan,
        "hfov_deg": args.fov,
        "cam_tilt_deg": args.tilt,
        "license": args.license,
        "source": args.source if _is_url(args.source) else "",
        "notes": args.notes,
    }, indent=2), encoding="utf-8")

    print(f"\nwrote {out_mp4}\nwrote {out_json}")
    print(f"\nnext:\n  python main_assess.py {out_mp4} --stabilize --center")


if __name__ == "__main__":
    main()
