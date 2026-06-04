"""Detection evaluation against curated labels (branch C, P2).

Frame-level, class-agnostic matching of a detector's boxes to ground-truth
``LabelBox`` at an IoU threshold, aggregated to precision / recall / F1 / mean-IoU.
The same harness runs any detector exposing ``detect(frame) -> [Detection]`` (MOG2
now, YOLO later), over any curated clip, so MOG2-vs-YOLO is apples-to-apples.

MOG2 needs a few frames to build its background model, so the first ``warmup``
frames are excluded from the tally (GT in them is excluded too — fair to both).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from skyeye.datasets.schema import LabelBox
from skyeye.swifts.video_source import VideoFileSource

Box = tuple[float, float, float, float]  # x, y, w, h


def iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix, iy = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix) * max(0.0, iy2 - iy)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_frame(gts: list[Box], preds: list[Box], iou_thr: float = 0.5):
    """Greedy one-to-one match by descending IoU. Returns (tp, fp, fn, matched_ious)."""
    pairs = sorted(
        ((iou(g, p), gi, pi) for gi, g in enumerate(gts) for pi, p in enumerate(preds)),
        reverse=True,
    )
    used_g: set[int] = set()
    used_p: set[int] = set()
    ious: list[float] = []
    for v, gi, pi in pairs:
        if v < iou_thr:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        ious.append(v)
    return len(ious), len(preds) - len(used_p), len(gts) - len(used_g), ious


def _by_frame(labels: list[LabelBox]) -> dict[int, list[Box]]:
    out: dict[int, list[Box]] = defaultdict(list)
    for b in labels:
        out[b.frame].append((b.x, b.y, b.w, b.h))
    return out


def evaluate_video(video: str | Path, labels: list[LabelBox], detector, *,
                   iou_thr: float = 0.5, warmup: int = 10,
                   max_frames: int | None = None) -> dict:
    """Run ``detector`` over ``video``, match to ``labels``, return metrics.

    ``detector`` must expose ``detect(frame) -> [obj with .bbox]`` (e.g. MOG2Detector,
    created fresh per clip so its background model is clip-local).
    """
    gt_by_frame = _by_frame(labels)
    tp = fp = fn = 0
    iou_sum = 0.0
    n_matched = 0
    n_frames = 0
    with VideoFileSource(video) as s:
        for fi, frame in enumerate(s.frames()):
            if max_frames is not None and fi >= max_frames:
                break
            preds = [d.bbox for d in detector.detect(frame)]
            if fi < warmup:
                continue
            ftp, ffp, ffn, ious = match_frame(gt_by_frame.get(fi, []), preds, iou_thr)
            tp += ftp
            fp += ffp
            fn += ffn
            iou_sum += sum(ious)
            n_matched += len(ious)
            n_frames += 1
    return _metrics(tp, fp, fn, iou_sum, n_matched, n_frames)


def _metrics(tp: int, fp: int, fn: int, iou_sum: float, n_matched: int, n_frames: int) -> dict:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "frames": n_frames, "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "mean_iou": round(iou_sum / n_matched, 4) if n_matched else 0.0,
    }


def aggregate(per_clip: list[dict]) -> dict:
    """Micro-average (sum TP/FP/FN over all clips) of per-clip metric dicts."""
    tp = sum(m["tp"] for m in per_clip)
    fp = sum(m["fp"] for m in per_clip)
    fn = sum(m["fn"] for m in per_clip)
    frames = sum(m["frames"] for m in per_clip)
    iou_sum = sum(m["mean_iou"] * m["tp"] for m in per_clip)  # tp-weighted
    return _metrics(tp, fp, fn, iou_sum, tp, frames) | {"clips": len(per_clip)}
