#!/usr/bin/env python3
"""Evaluate a detector over a curated split (branch C, P2).

Reads curated manifests, runs the detector over each clip's video (pulled from the
dataset zip or a media dir), matches boxes to the labels, and reports detection
precision / recall / F1 / mean-IoU — per clip and micro-averaged.

    python scripts/eval_detector.py --curated data/datasets/curated/anti-uav \
        --split val --media-zip data/datasets/anti-uav/anti-uav300.zip \
        --detector mog2 --limit 10 --max-frames 300

The same harness runs MOG2 now and YOLO later (``--detector yolo --weights x.pt``),
so the comparison is apples-to-apples. MOG2 on moving-camera footage is expected to
score poorly (lots of false positives) — that gap is the point of the comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root for `skyeye`

from skyeye.core.detector import MOG2Detector
from skyeye.datasets.evaluate import aggregate, evaluate_video
from skyeye.datasets.schema import read_labels


def _make_detector(kind: str, weights: str | None):
    if kind == "mog2":
        return lambda: MOG2Detector()
    if kind == "yolo":
        try:
            from skyeye.datasets.yolo_detector import YoloDetector  # optional
        except ImportError as exc:
            sys.exit(f"yolo detector unavailable: {exc} (pip install ultralytics, pass --weights)")
        if not weights:
            sys.exit("--detector yolo requires --weights <model.pt>")
        return lambda: YoloDetector(weights)
    sys.exit(f"unknown detector: {kind}")


def _resolve_media(media: str, zf: zipfile.ZipFile | None, media_dir: Path | None,
                   tmp: Path) -> Path | None:
    """Return a real file path for a manifest 'media' ref (extract from zip if needed)."""
    if media_dir is not None:
        p = media_dir / media
        return p if p.exists() else None
    if zf is not None and media in zf.namelist():
        dest = tmp / Path(media).name
        with zf.open(media) as src, dest.open("wb") as out:
            out.write(src.read())
        return dest
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curated", required=True, help="curated dataset dir")
    ap.add_argument("--split", required=True, help="split subdir (train/val/test/all)")
    ap.add_argument("--media-zip", default=None, help="dataset zip holding the videos")
    ap.add_argument("--media-dir", default=None, help="dir holding the videos (alt to zip)")
    ap.add_argument("--detector", default="mog2", choices=["mog2", "yolo"])
    ap.add_argument("--weights", default=None, help="yolo weights (.pt)")
    ap.add_argument("--iou", type=float, default=0.5, help="match IoU threshold")
    ap.add_argument("--warmup", type=int, default=10, help="frames to skip (detector warmup)")
    ap.add_argument("--max-frames", type=int, default=None, help="cap frames per clip")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N clips")
    ap.add_argument("--out", default=None, help="write the report json here")
    args = ap.parse_args()

    split_dir = Path(args.curated) / args.split
    manifests = sorted(split_dir.glob("*.json"))[:args.limit]
    if not manifests:
        sys.exit(f"no manifests in {split_dir}")

    make_detector = _make_detector(args.detector, args.weights)
    zf = zipfile.ZipFile(args.media_zip) if args.media_zip else None
    media_dir = Path(args.media_dir) if args.media_dir else None

    per_clip = []
    skipped = []
    for man_path in manifests:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        labels = read_labels(split_dir / man["label_file"])
        with tempfile.TemporaryDirectory() as td:
            video = _resolve_media(man["media"], zf, media_dir, Path(td))
            if video is None:
                skipped.append(man["clip"])
                continue
            m = evaluate_video(video, labels, make_detector(), iou_thr=args.iou,
                               warmup=args.warmup, max_frames=args.max_frames)
        m["clip"] = man["clip"]
        per_clip.append(m)
        print(f"{man['clip']:<28} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} mIoU={m['mean_iou']:.3f} (fp={m['fp']} fn={m['fn']})")

    report = {
        "detector": args.detector, "split": args.split, "iou_thr": args.iou,
        "overall": aggregate(per_clip) if per_clip else {},
        "skipped": skipped, "per_clip": per_clip,
    }
    print("\nOVERALL:", json.dumps(report["overall"]))
    if skipped:
        print(f"skipped (no media): {len(skipped)} — {skipped[:5]}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
