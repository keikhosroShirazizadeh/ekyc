"""Torch-free extraction of the two streams the sync model consumes.

Shared by training (dataset.py) and serving (avsync/infer.py) so the exact same
pre-processing runs in both places.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .audio import HOP, SAMPLE_RATE, extract_audio, log_mel

FPS = 25
V_SIZE = 64
A_FRAMES = 20
A_MELS = 80


def extract_streams(path: str | Path, cache_dir: Path | None = None,
                    with_stats: bool = False):
    """-> mouth frames uint8 (T, 64, 64) resampled to 25 fps, and log-mel (80, ~4T)."""
    path = Path(path)
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        npz = cache_dir / (path.stem + ".npz")
        if npz.exists() and not with_stats:
            d = np.load(npz)
            return d["frames"], d["mel"]

    import cv2

    from .face import FaceAnalyzer

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
    if not (1 < src_fps < 240):
        src_fps = FPS
    frames, stats, idx, next_t = [], [], 0, 0.0
    with FaceAnalyzer() as fa:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx / src_fps + 1e-6 >= next_t:
                obs = fa.analyze(frame)
                frames.append(fa.mouth_crop(frame, obs, V_SIZE) if obs.found
                              else np.zeros((V_SIZE, V_SIZE), np.uint8))
                if with_stats:
                    stats.append({"found": obs.found, "yaw": obs.yaw, "ear": obs.ear,
                                  "mouth_open": obs.mouth_open,
                                  "sharpness": obs.quality.get("sharpness", 0.0),
                                  "face": fa.face_crop(frame, obs) if obs.found else None})
                next_t += 1.0 / FPS
            idx += 1
    cap.release()

    frames = np.stack(frames) if frames else np.zeros((0, V_SIZE, V_SIZE), np.uint8)
    mel = log_mel(extract_audio(path), SAMPLE_RATE)
    if cache_dir and not with_stats:
        np.savez_compressed(cache_dir / (path.stem + ".npz"), frames=frames, mel=mel)
    return (frames, mel, stats) if with_stats else (frames, mel)


def audio_window(mel: np.ndarray, v_start: int, n: int = A_FRAMES) -> np.ndarray:
    """(1, 80, 20) log-mel patch aligned to the video window starting at v_start."""
    a_start = int(round(v_start * (SAMPLE_RATE / HOP) / FPS))
    patch = mel[:, max(a_start, 0):max(a_start, 0) + n]
    if patch.shape[1] < n:
        patch = np.pad(patch, ((0, 0), (0, n - patch.shape[1])), constant_values=np.log(1e-6))
    return patch[None].astype(np.float32)
