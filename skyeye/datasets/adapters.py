"""Dataset-native label formats -> internal ``LabelBox`` (branch C, P1).

Each adapter is a pure function (native text/dict -> ``list[LabelBox]``) so it is
trivially unit-testable without the (heavy, license-restricted) media. Source
formats are documented in ``catalog/datasets.json``.
"""

from __future__ import annotations

import re

from skyeye.datasets.schema import LabelBox

# ----------------------------------------------------------------------------- Anti-UAV


def from_anti_uav(seq: dict, cls: str = "drone") -> list[LabelBox]:
    """Anti-UAV per-sequence json: ``{'exist':[0/1...], 'gt_rect':[[x,y,w,h]...]}``.

    ``gt_rect`` is already top-left xywh (our schema); a box is emitted only on
    frames where ``exist`` is truthy and the rect is positive. Frame index is the
    0-based position in the lists (matches 0-based video frames).
    """
    exist = seq.get("exist", [])
    rects = seq.get("gt_rect", [])
    out: list[LabelBox] = []
    for i, (e, r) in enumerate(zip(exist, rects, strict=False)):
        if not e or not r or len(r) != 4:
            continue
        x, y, w, h = r
        if w <= 0 or h <= 0:
            continue
        out.append(LabelBox(i, float(x), float(y), float(w), float(h), cls))
    return out


# ----------------------------------------------------------------------------- NPS-Drones

_NPS_LINE = re.compile(r"time_layer:\s*(\d+)\s*detections:\s*(.*)", re.IGNORECASE)
_NPS_TUPLE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")


def from_nps(text: str, cls: str = "drone", one_based: bool = True) -> list[LabelBox]:
    """NPS gt (``Clip_<N>_gt.txt``): ``time_layer: F detections: (x1,y1,x2,y2), ...``.

    Boxes are corner xyxy -> converted to xywh. ``time_layer`` is 1-based in the
    source; with ``one_based`` we shift to 0-based to match video frames. Multiple
    tuples on a line become separate boxes (track_id by order).
    """
    out: list[LabelBox] = []
    for line in text.splitlines():
        m = _NPS_LINE.search(line)
        if not m:
            continue
        frame = int(m.group(1)) - (1 if one_based else 0)
        if frame < 0:
            frame = 0
        for tid, t in enumerate(_NPS_TUPLE.finditer(m.group(2))):
            x1, y1, x2, y2 = (int(v) for v in t.groups())
            x, y = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            if w <= 0 or h <= 0:
                continue
            out.append(LabelBox(frame, float(x), float(y), float(w), float(h), cls, tid))
    return out


# ----------------------------------------------------------------------------- Drone-vs-Bird


def from_drone_vs_bird(text: str, default_cls: str = "drone") -> list[LabelBox]:
    """WOSDETC gt: per line ``framenum num_objs (x y w h [class])*``.

    The optional class token is detected from the token count (5 fields/obj when a
    class is present, else 4). track_id is the per-frame object index.
    """
    out: list[LabelBox] = []
    for line in text.splitlines():
        toks = line.split()
        if len(toks) < 2:
            continue
        try:
            frame, n = int(toks[0]), int(toks[1])
        except ValueError:
            continue
        rest = toks[2:]
        group = 5 if n > 0 and len(rest) >= 5 * n else 4
        for k in range(n):
            g = rest[k * group:(k + 1) * group]
            if len(g) < 4:
                break
            try:
                x, y, w, h = (float(v) for v in g[:4])
            except ValueError:
                continue
            cls = g[4] if group == 5 and len(g) >= 5 else default_cls
            if w <= 0 or h <= 0:
                continue
            out.append(LabelBox(frame, x, y, w, h, str(cls), k))
    return out


ADAPTERS = {
    "anti-uav": from_anti_uav,
    "nps-drones": from_nps,
    "drone-vs-bird": from_drone_vs_bird,
}
