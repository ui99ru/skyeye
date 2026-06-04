#!/usr/bin/env python3
"""Export a curated dataset to YOLO training format (branch C, P2).

YOLO trains on images, our curated labels are per-frame on videos — so this
samples frames (every ``--stride``) from each curated clip's video, writes the
JPEG + a YOLO label txt (``class cx cy w h``, normalised), and a ``data.yaml``.
Frames with no label become empty txts (background negatives — they teach the net
*not* to fire on clutter, the exact failure MOG2 had).

    python scripts/export_yolo.py --curated data/datasets/curated/anti-uav \
        --media-zip data/datasets/anti-uav/anti-uav300.zip \
        --out data/datasets/yolo/anti-uav --splits train,val --stride 12

Runs in the cv2 env (.venv); the resulting folder trains in the CUDA env.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root for `skyeye`

import cv2

from skyeye.datasets.schema import read_labels
from skyeye.swifts.video_source import VideoFileSource

CLASS_ID = 0  # single class: drone


def _resolve_media(media: str, zf, media_dir, tmp: Path):
    if media_dir is not None:
        p = media_dir / media
        return p if p.exists() else None
    if zf is not None and media in zf.namelist():
        dest = tmp / Path(media).name
        with zf.open(media) as src, dest.open("wb") as out:
            out.write(src.read())
        return dest
    return None


def _yolo_line(b, w: int, h: int) -> str | None:
    cx, cy = (b.x + b.w / 2) / w, (b.y + b.h / 2) / h
    nw, nh = b.w / w, b.h / h
    if not (0 < nw <= 1 and 0 < nh <= 1):
        return None
    cx, cy = min(max(cx, 0.0), 1.0), min(max(cy, 0.0), 1.0)
    return f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def _export_clip(video: Path, labels, w: int, h: int, clip: str,
                 img_dir: Path, lbl_dir: Path, stride: int, max_frames: int | None):
    by_frame: dict[int, list] = {}
    for b in labels:
        by_frame.setdefault(b.frame, []).append(b)
    n_img = n_pos = 0
    with VideoFileSource(video) as s:
        for fi, frame in enumerate(s.frames()):
            if max_frames is not None and fi >= max_frames:
                break
            if fi % stride:
                continue
            fw = w or frame.width
            fh = h or frame.height
            lines = [ln for b in by_frame.get(fi, []) if (ln := _yolo_line(b, fw, fh))]
            stem = f"{clip}_{fi:06d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame.image)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            n_img += 1
            n_pos += bool(lines)
    return n_img, n_pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curated", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--media-zip", default=None)
    ap.add_argument("--media-dir", default=None)
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--stride", type=int, default=12, help="keep every Nth frame")
    ap.add_argument("--limit", type=int, default=None, help="clips per split")
    ap.add_argument("--max-frames", type=int, default=None, help="cap frames per clip")
    args = ap.parse_args()

    curated, out = Path(args.curated), Path(args.out)
    zf = zipfile.ZipFile(args.media_zip) if args.media_zip else None
    media_dir = Path(args.media_dir) if args.media_dir else None
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    totals = {}
    for split in splits:
        img_dir = out / "images" / split
        lbl_dir = out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        manifests = sorted((curated / split).glob("*.json"))[:args.limit]
        n_img = n_pos = n_clip = 0
        for man_path in manifests:
            man = json.loads(man_path.read_text(encoding="utf-8"))
            labels = read_labels(curated / split / man["label_file"])
            with tempfile.TemporaryDirectory() as td:
                video = _resolve_media(man["media"], zf, media_dir, Path(td))
                if video is None:
                    continue
                ci, cp = _export_clip(video, labels, man.get("frame_w") or 0,
                                      man.get("frame_h") or 0, man["clip"],
                                      img_dir, lbl_dir, args.stride, args.max_frames)
            n_img += ci
            n_pos += cp
            n_clip += 1
        totals[split] = {"clips": n_clip, "images": n_img, "positives": n_pos,
                         "negatives": n_img - n_pos}
        print(f"{split}: {n_clip} clips -> {n_img} imgs ({n_pos} pos, {n_img - n_pos} neg)")

    yaml = ["path: " + str(out.resolve())]
    for split in splits:
        yaml.append(f"{'train' if split == 'train' else 'val'}: images/{split}")
    yaml += ["names:", "  0: drone"]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    (out / "export_summary.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
    print("wrote", out / "data.yaml")


if __name__ == "__main__":
    main()
