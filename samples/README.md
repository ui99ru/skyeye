# samples/ — drone clips for the video assessor (branch C)

Drop a clip here next to a JSON manifest of the same name and run:

```bash
python main_assess.py samples/flyby.mp4              # reads samples/flyby.json
python main_assess.py samples/flyby.mp4 --stabilize  # if the camera shakes / pans
```

## Manifest format (`<name>.json`)

The pixels don't carry the drone's size or the lens, so each clip needs:

```json
{
  "wingspan_m": 1.2,
  "hfov_deg": 60,
  "cam_tilt_deg": 8,
  "license": "CC-BY-4.0",
  "source": "https://example.org/clip",
  "notes": "Skywalker X5, tripod, ~30 m closest approach"
}
```

Only `wingspan_m`, `hfov_deg`, `cam_tilt_deg` affect the geometry; `license`/
`source`/`notes` are for provenance. Missing keys fall back to defaults
(0.85 m / 66° / 0°). CLI flags (`--wingspan/--fov/--tilt`) override the manifest.

## What makes a clip work

- **Drone visible against sky**, ≥ ~15-20 px wide.
- **Static camera** for the plain MOG2 path; for shaky or follow-the-drone footage
  add `--stabilize` (ego-motion compensation) — that covers most real clips.
- Know the **wingspan** (to turn apparent size into range) and the **camera FOV**.

## Where to find clips

Drone-detection datasets (best match): Drone-vs-Bird Challenge, Anti-UAV,
NPS-Drones/FL-Drones, Kaggle "Drone Detection Dataset". Open stock: Pexels,
Pixabay, Wikimedia Commons. YouTube via `yt-dlp` (use the Creative-Commons filter).
Best accuracy: film it yourself on a tripod and record the wingspan + FOV.

## One-command download + prepare (run locally)

`scripts/prepare_clip.py` wraps `yt-dlp` + `ffmpeg`: downloads, trims, downscales,
and writes the manifest into `samples/` in one go (the sandbox blocks YouTube, so
run it on your own machine; `pip install yt-dlp` first):

```bash
python scripts/prepare_clip.py "https://youtu.be/ID" --name flyby \
    --wingspan 1.0 --fov 60 --tilt 5 --start 00:03 --duration 6 --license "CC-BY-4.0"
python main_assess.py samples/flyby.mp4 --stabilize --center
```

A local file works too (skips the download): `prepare_clip.py myclip.mov --name flyby --wingspan 1.0`.

## Committing video to git

Videos are heavy binaries — use **Git LFS** for real clips:

```bash
git lfs install
git lfs track "samples/*.mp4" "samples/*.mov" "samples/*.webm"
git add .gitattributes samples/flyby.mp4 samples/flyby.json
```

(`.gitattributes` here already routes common video extensions through LFS.)
Keep clips short (a few seconds, ≤720p) regardless.
