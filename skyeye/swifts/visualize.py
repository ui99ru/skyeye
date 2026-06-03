"""Branch B visualisation (change-order v2) — see what the pipeline sees.

Render an annotated tracking video (track boxes + ids over the footage) and a
spectrogram image, so detection/tracking quality and the call band can be judged
by eye. Uses only OpenCV (no extra plotting dependency).

    python -m skyeye.swifts.visualize <video> [out_dir]
        -> <out_dir>/annotated.mp4 + <out_dir>/spectrogram.png
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from skyeye.core.detector import MOG2Detector
from skyeye.core.tracker import MultiObjectTracker
from skyeye.swifts.spectro import spectrogram
from skyeye.swifts.video_source import VideoFileSource


def annotate_video(video_path: str | Path, out_path: str | Path, *,
                   detector=None, tracker=None) -> Path:
    """Write ``out_path`` with track boxes + ids drawn over each frame."""
    detector = detector or MOG2Detector()
    tracker = tracker or MultiObjectTracker()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    writer = None
    with VideoFileSource(video_path) as src:
        fps = src.fps
        for fi, frame in enumerate(src.frames()):
            img = frame.image
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (frame.width, frame.height))
            tracks = tracker.update(detector.detect(frame))
            for t in tracks:
                x, y, w, h = (int(v) for v in t.bbox)
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img, str(t.id), (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 1)
            cv2.putText(img, f"f{fi} tracks={len(tracks)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            writer.write(img)
    if writer is not None:
        writer.release()
    return out_path


def save_spectrogram(samples: np.ndarray, sr: int, out_path: str | Path, *,
                     max_hz: float = 12000.0, width: int = 900, height: int = 300) -> Path:
    """Write a log-power spectrogram image (low freq at bottom, time across)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f, _, sxx = spectrogram(samples, sr, nperseg=2048, noverlap=1024)
    sel = f <= max_hz
    img = np.log10(sxx[sel] + 1e-12)
    img = ((img - img.min()) / (np.ptp(img) + 1e-9) * 255).astype(np.uint8)
    img = cv2.applyColorMap(cv2.flip(img, 0), cv2.COLORMAP_MAGMA)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out_path), img)
    return out_path


def main() -> None:
    import sys

    if len(sys.argv) < 2:
        print("usage: python -m skyeye.swifts.visualize <video> [out_dir]")
        raise SystemExit(2)
    from skyeye.swifts.audio import extract_audio, load_wav

    video = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("runs")
    annot = annotate_video(video, out_dir / "annotated.mp4")
    wav = extract_audio(video, out_dir / f"{video.stem}.wav")
    samples, sr = load_wav(wav)
    spec = save_spectrogram(samples, sr, out_dir / "spectrogram.png")
    print(f"wrote {annot}\nwrote {spec}")


if __name__ == "__main__":
    main()
