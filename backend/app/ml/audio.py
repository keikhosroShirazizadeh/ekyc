"""Dependency-light log-mel spectrogram (numpy + scipy only).

Kept free of librosa/torchaudio so the inference container stays small.
"""
from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 160          # 10 ms  -> 100 frames/sec
N_MELS = 80
FMIN, FMAX = 55.0, 7600.0


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS,
                   fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    mels = np.linspace(_hz_to_mel(np.array(fmin)), _hz_to_mel(np.array(fmax)), n_mels + 2)
    freqs = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = bins[i], bins[i + 1], bins[i + 2]
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        right = min(right, fb.shape[1] - 1)
        for k in range(left, center):
            fb[i, k] = (k - left) / max(center - left, 1)
        for k in range(center, right):
            fb[i, k] = (right - k) / max(right - center, 1)
    return fb


_FB = mel_filterbank()


def log_mel(wav: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """(n_mels, T) log-mel spectrogram, 10 ms hop."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return np.zeros((N_MELS, 0), dtype=np.float32)
    wav = wav / (np.abs(wav).max() + 1e-6)
    pad = N_FFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect" if wav.size > pad else "constant")
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    if n_frames <= 0:
        return np.zeros((N_MELS, 0), dtype=np.float32)
    window = np.hanning(N_FFT).astype(np.float32)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = padded[idx] * window
    spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)).T ** 2
    mel = _FB @ spec
    return np.log(mel + 1e-6).astype(np.float32)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
    return data, sr


def extract_audio(video_path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any container to mono float32 PCM using ffmpeg."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path),
               "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", tmp.name]
        subprocess.run(cmd, check=True, timeout=120)
        wav, got_sr = read_wav(tmp.name)
    if got_sr != sr and wav.size:
        x = np.linspace(0, 1, wav.size, endpoint=False)
        xi = np.linspace(0, 1, int(wav.size * sr / got_sr), endpoint=False)
        wav = np.interp(xi, x, wav).astype(np.float32)
    return wav
