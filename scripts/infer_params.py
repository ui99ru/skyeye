#!/usr/bin/env python3
"""Guess a clip's FOV + wingspan from its source metadata (run locally).

The pixels carry neither the camera FOV nor the drone's true size, so the
assessor needs both as priors (``samples.py``). When a clip came from YouTube we
*can* mine a weak signal from the video's text metadata: ``yt-dlp --dump-json``
gives the title / tags / description / uploader, and those usually name the camera
(GoPro, DJI, phone) and the aircraft class (RC plane, FPV quad, Mavic). This maps
those keywords to a plausible **prior** and writes it into the sidecar manifest.

    python scripts/infer_params.py --dir data/video           # all manifests in a dir
    python scripts/infer_params.py data/video/static1.mp4     # one clip
    python scripts/infer_params.py --dir data/video --dry-run # print, don't write

This is a *prior*, not a measurement — wingspan cannot be recovered from a
monocular video (the scale ambiguity that is the project's central finding). The
assessor already reports a range/P(hit) band over a grid of priors; this just
centres that grid more sensibly. Every value written records its provenance
(``hfov_source`` / ``wingspan_source``) and a low-confidence flag.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root for `skyeye`

from skyeye.firing.model_catalog import identify, load_catalog
from skyeye.firing.samples import (
    DEFAULT_HFOV_DEG,
    DEFAULT_WINGSPAN_M,
    manifest_path,
)

# (keywords, hfov_deg, label). First match wins; order = most specific first.
FOV_RULES: list[tuple[tuple[str, ...], float, str]] = [
    (("gopro", "fpv", "action cam", "actioncam", "insta360", "wide angle", "wide-angle"),
     120.0, "action/FPV wide lens"),
    # "dji phantom" qualified — bare "phantom" collides with the RC F-4 Phantom jet.
    (("dji", "mavic", "dji phantom", "air 2", "air 3", "mini 2", "mini 3", "mini 4", "avata"),
     84.0, "DJI-class gimbal cam"),
    # whole device names only — bare "phone" substring-matches microphone/megaphone.
    (("iphone", "android", "smartphone"),
     68.0, "smartphone"),
    (("telephoto", "zoom lens", "telelens", "300mm", "600mm", "supertele"),
     30.0, "telephoto"),
]

# Wingspan now comes from the model catalog (skyeye/firing/model_catalog.py):
# identify the model by alias, read its wingspan from spec. See catalog/models.json.


def _first_match(haystack: str, rules):
    for keywords, value, label in rules:
        for kw in keywords:
            if kw in haystack:
                return value, f"{label} (matched '{kw}')"
    return None, None


def _fetch_metadata(url: str) -> dict | None:
    """``yt-dlp --dump-json`` for a URL (no download); None on failure."""
    try:
        out = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--dump-json", "--skip-download", url],
            check=True, capture_output=True, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"  ! metadata fetch failed: {exc}")
        return None
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        return None


def _infer(meta: dict, catalog) -> dict:
    """Map a video's text metadata to FOV (camera keyword) + wingspan (model
    catalog) priors, with provenance and a manned-aircraft flag."""
    title = str(meta.get("title", "")).lower()
    tags = " ".join(meta.get("tags") or []).lower()
    rest = " ".join(str(meta.get(k, "")) for k in ("description", "uploader")).lower()
    cats = " ".join(meta.get("categories") or []).lower()
    full = " ".join((title, tags, rest, cats))

    hfov, hfov_why = _first_match(full, FOV_RULES)
    # Identify by priority tier: title, then title+tags, then everything — so the
    # title's model beats a stray model name buried in the description (e.g. an FPV
    # clip whose description happens to say "rc airplane").
    model = alias = None
    for tier in (title, title + " " + tags, full):
        model, alias = identify(tier, catalog)
        if model is not None:
            break

    out = {
        "hfov_deg": hfov if hfov is not None else DEFAULT_HFOV_DEG,
        "hfov_source": ("title-keyword: " + hfov_why) if hfov_why
                       else f"default {DEFAULT_HFOV_DEG}° (no camera keyword)",
        "param_confidence": "low (text-keyword / catalog prior, not a measurement)",
    }
    if model is not None:
        out["model"] = model.name
        out["model_class"] = model.cls
        out["wingspan_m"] = model.wingspan_m
        out["wingspan_source"] = f"catalog: {model.name} (matched '{alias}'; {model.source})"
    else:
        out["model"] = None
        out["model_class"] = None
        out["wingspan_m"] = DEFAULT_WINGSPAN_M
        out["wingspan_source"] = f"default {DEFAULT_WINGSPAN_M} m (no catalog match)"
    return out


def _process(json_path: Path, catalog, *, dry_run: bool) -> None:
    if not json_path.exists():
        print(f"{json_path.name}: no manifest, skip")
        return
    man = json.loads(json_path.read_text(encoding="utf-8"))
    url = man.get("source", "")
    if not url.startswith("http"):
        print(f"{json_path.name}: no source URL (local clip?), skip")
        return

    print(f"{json_path.name}: fetching metadata…")
    meta = _fetch_metadata(url)
    if meta is None:
        return
    inferred = _infer(meta, catalog)
    print(f"  title: {meta.get('title', '')[:70]}")
    print(f"  model    : {inferred['model'] or '(no catalog match)'}")
    print(f"  hfov_deg  {inferred['hfov_deg']:>5}  ({inferred['hfov_source']})")
    print(f"  wingspan_m{inferred['wingspan_m']:>6}  ({inferred['wingspan_source']})")
    if inferred["model_class"] == "manned":
        print("  ! MANNED aircraft — not a drone; likely out of scope for this assessor")

    # The "static/tripod" placeholder note was wrong (these clips pan/follow) —
    # correct it so downstream readers run --stabilize and treat size as a prior.
    inferred["notes"] = ("flyby; camera NOT static — run with --stabilize; "
                         "size from model catalog (low-confidence prior, not measured)")

    if dry_run:
        print("  (dry-run: not written)")
        return
    man.update(inferred)
    json_path.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {json_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="a single video/manifest to process")
    ap.add_argument("--dir", default=None, help="process every *.json manifest in a directory")
    ap.add_argument("--dry-run", action="store_true", help="print priors, don't write")
    args = ap.parse_args()

    if args.dir:
        paths = sorted(Path(args.dir).glob("*.json"))
        if not paths:
            sys.exit(f"no .json manifests in {args.dir}")
    elif args.video:
        paths = [manifest_path(args.video)]
    else:
        sys.exit("give a video/manifest path or --dir")

    catalog = load_catalog()
    for p in paths:
        _process(p, catalog, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
