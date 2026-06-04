#!/usr/bin/env python3
"""Curate a labelled drone dataset into the internal format (branch C, P1).

Runs the right label adapter, scores each clip with the quality gate, and writes
per-clip label CSVs + manifests into an output tree — without copying the (heavy,
license-restricted) media, which the manifest just points back to.

    # Anti-UAV300 straight from the downloaded zip (no 6 GB extraction):
    python scripts/build_dataset.py --dataset anti-uav \
        --src data/datasets/anti-uav/anti-uav300.zip \
        --out data/datasets/curated/anti-uav --frame-size 1920x1080

    # NPS-Drones (annotation dir of Clip_<N>_gt.txt):
    python scripts/build_dataset.py --dataset nps-drones \
        --src data/datasets/nps-drones/annotations/Video_Annotation \
        --out data/datasets/curated/nps-drones --frame-size 1920x1080

Output: ``<out>/<split>/<clip>.labels.csv`` + ``<clip>.json`` (manifest with the
quality verdict, media pointer, dataset license/POV from catalog/datasets.json),
plus ``<out>/summary.json``. ``--limit N`` samples the first N clips.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root for `skyeye`

from skyeye.datasets.adapters import from_anti_uav, from_drone_vs_bird, from_nps
from skyeye.datasets.quality import assess_clip
from skyeye.datasets.schema import write_labels

REGISTRY = Path(__file__).resolve().parent.parent / "catalog" / "datasets.json"


def _registry_entry(dataset_id: str) -> dict:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    for d in data["models"] if "models" in data else data["datasets"]:
        if d.get("id") == dataset_id:
            return d
    return {}


def _parse_size(s: str | None) -> tuple[int, int]:
    if not s:
        return (0, 0)
    w, h = s.lower().split("x")
    return (int(w), int(h))


def _iter_anti_uav(src: Path, modality: str, limit: int | None):
    """Yield (split, clip, boxes, media_ref) from the Anti-UAV zip or dir."""
    if src.suffix == ".zip":
        z = zipfile.ZipFile(src)
        seqs = sorted({p.rsplit("/", 1)[0] for p in z.namelist()
                       if p.endswith(f"/{modality}.json")})
        for s in seqs[:limit]:
            seq = json.loads(z.read(f"{s}/{modality}.json").decode("utf-8", "replace"))
            yield s.split("/")[0], s.split("/")[-1], from_anti_uav(seq), f"{s}/{modality}.mp4"
    else:
        for j in sorted(src.rglob(f"{modality}.json"))[:limit]:
            seq = json.loads(j.read_text(encoding="utf-8"))
            split = j.parent.parent.name
            yield split, j.parent.name, from_anti_uav(seq), str(j.with_name(f"{modality}.mp4"))


def _iter_nps(src: Path, limit: int | None):
    for txt in sorted(src.rglob("*_gt.txt"))[:limit]:
        clip = txt.stem.replace("_gt", "")
        yield "all", clip, from_nps(txt.read_text(encoding="utf-8", errors="replace")), f"{clip}.*"


def _iter_drone_vs_bird(src: Path, limit: int | None):
    for txt in sorted(src.rglob("*.txt"))[:limit]:
        boxes = from_drone_vs_bird(txt.read_text(encoding="utf-8"))
        yield "train", txt.stem, boxes, f"{txt.stem}.*"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                    choices=["anti-uav", "nps-drones", "drone-vs-bird"])
    ap.add_argument("--src", required=True, help="zip or directory of native labels")
    ap.add_argument("--out", required=True, help="output directory for the curated set")
    ap.add_argument("--modality", default="visible", help="anti-uav: visible | infrared")
    ap.add_argument("--frame-size", default=None, help="WxH (enables the frame-fill check)")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N clips")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    fw, fh = _parse_size(args.frame_size)
    entry = _registry_entry(args.dataset)

    if args.dataset == "anti-uav":
        it = _iter_anti_uav(src, args.modality, args.limit)
    elif args.dataset == "nps-drones":
        it = _iter_nps(src, args.limit)
    else:
        it = _iter_drone_vs_bird(src, args.limit)

    n_pass = n_total = 0
    per_split: dict[str, dict[str, int]] = {}
    for split, clip, boxes, media in it:
        n_total += 1
        verdict = assess_clip(boxes, fw, fh)
        split_dir = out / split
        write_labels(split_dir / f"{clip}.labels.csv", boxes)
        (split_dir / f"{clip}.json").write_text(json.dumps({
            "dataset": args.dataset,
            "split": split,
            "clip": clip,
            "modality": args.modality if args.dataset == "anti-uav" else None,
            "media": media,
            "label_file": f"{clip}.labels.csv",
            "frame_w": fw or None,
            "frame_h": fh or None,
            "license": entry.get("license", ""),
            "pov": entry.get("pov", ""),
            "quality_ok": verdict.ok,
            "quality_reasons": verdict.reasons,
            "quality_stats": verdict.stats,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        bucket = per_split.setdefault(split, {"pass": 0, "total": 0})
        bucket["total"] += 1
        bucket["pass"] += int(verdict.ok)
        n_pass += int(verdict.ok)

    out.mkdir(parents=True, exist_ok=True)
    summary = {"dataset": args.dataset, "clips": n_total, "passed": n_pass,
               "quarantined": n_total - n_pass, "per_split": per_split,
               "frame_size": [fw, fh] if (fw and fh) else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
