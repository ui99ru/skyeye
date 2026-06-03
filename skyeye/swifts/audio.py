"""Audio I/O for branch B (change-order v2, C7).

Pull the audio track out of a clip and load it as a mono float signal. Uses the
ffmpeg binary bundled by ``imageio-ffmpeg`` (no system install needed) and
``soundfile`` for WAV reading.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def extract_audio(video_path: str | Path, wav_path: str | Path, *, sr: int = 22050) -> Path:
    """Extract the audio track of ``video_path`` to a mono WAV at ``sr``."""
    import imageio_ffmpeg

    video_path, wav_path = Path(video_path), Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", str(wav_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return wav_path


def load_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV as ``(samples_float_mono, sample_rate)``."""
    x, sr = sf.read(str(path), dtype="float32")
    if x.ndim > 1:  # downmix to mono
        x = x.mean(axis=1)
    return x, int(sr)
