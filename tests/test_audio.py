"""Branch B audio: call detection + I/O (change-order v2, C7)."""

import subprocess

import numpy as np
import soundfile as sf

from skyeye.swifts.audio import extract_audio, load_wav
from skyeye.swifts.calls import AUDIO_COLUMNS, detect_calls, write_audio_csv

SR = 22050


def _tone(freq, dur, sr=SR, amp=0.5):
    t = np.arange(int(sr * dur)) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def _bursts(freq, starts, burst_s=0.15, total_s=2.0, sr=SR):
    x = np.zeros(int(sr * total_s))
    for s in starts:
        i0, i1 = int(s * sr), int((s + burst_s) * sr)
        x[i0:i1] += _tone(freq, (i1 - i0) / sr, sr)
    return x


def test_detects_in_band_bursts():
    x = _bursts(6000.0, starts=[0.2, 0.8, 1.4])
    act = detect_calls(x, SR)
    assert len(act.onsets_ms) == 3       # three screams
    assert act.call_event.max() == 1


def test_rejects_out_of_band_tone():
    # a loud continuous 1 kHz tone is not a call (below the 4-9 kHz band)
    x = _tone(1000.0, 2.0)
    act = detect_calls(x, SR)
    assert len(act.onsets_ms) == 0
    assert act.call_event.max() == 0


def test_silence_has_no_calls():
    act = detect_calls(np.zeros(SR), SR)
    assert act.call_event.max() == 0


def test_audio_csv_roundtrip(tmp_path):
    x = _bursts(6000.0, starts=[0.3, 1.0])
    act = detect_calls(x, SR)
    path = write_audio_csv(tmp_path / "audio.csv", act)
    header = path.read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == AUDIO_COLUMNS
    n_rows = len(path.read_text(encoding="utf-8").splitlines()) - 1
    assert n_rows == len(act.t_ms)


def test_load_wav_roundtrip(tmp_path):
    x = _tone(6000.0, 0.5).astype("float32")
    wav = tmp_path / "t.wav"
    sf.write(str(wav), x, SR)
    y, sr = load_wav(wav)
    assert sr == SR
    assert len(y) == len(x)


def test_extract_audio_from_video(tmp_path):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    clip = tmp_path / "tone.mp4"
    # synthesise a 1 s clip: 6 kHz sine audio + black video
    subprocess.run([
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "sine=frequency=6000:duration=1",
        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1",
        "-shortest", str(clip),
    ], check=True, capture_output=True)

    wav = extract_audio(clip, tmp_path / "out.wav", sr=SR)
    y, sr = load_wav(wav)
    assert sr == SR
    assert len(y) > SR * 0.5            # ~1 s of audio recovered
    # the 6 kHz tone survives extraction: it dominates the spectrum
    from skyeye.swifts.spectro import spectrogram
    f, _, sxx = spectrogram(y, SR)
    peak_hz = f[sxx.mean(axis=1).argmax()]
    assert 5500 < peak_hz < 6500
