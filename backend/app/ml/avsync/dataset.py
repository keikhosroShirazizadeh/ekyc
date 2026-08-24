"""Self-supervised dataset for A/V sync training.

Point it at a folder of talking-head videos (any codec ffmpeg reads):

    data/avsync/train/*.mp4      genuine, in-sync recordings

Positives are aligned audio/video windows; negatives are windows whose audio was
shifted in time or borrowed from a different clip. No manual labels needed.
Prepare once with `--cache` so MediaPipe runs a single time per video.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..avstream import A_FRAMES, A_MELS, FPS, V_SIZE, audio_window, extract_streams
from .model import V_FRAMES

VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
MIN_SHIFT = 8          # frames (0.32 s) - anything closer counts as "still in sync"


class AVSyncDataset(Dataset):
    def __init__(self, root: str | Path, cache: str | Path | None = None,
                 samples_per_video: int = 40):
        root = Path(root)
        self.files = sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
        if not self.files:
            raise FileNotFoundError(f"no videos under {root}")
        self.cache = Path(cache) if cache else None
        self.n = samples_per_video
        self._mem: dict[int, tuple] = {}

    def __len__(self): return len(self.files) * self.n

    def _streams(self, fi: int):
        if fi not in self._mem:
            self._mem[fi] = extract_streams(self.files[fi], self.cache)
        return self._mem[fi]

    def __getitem__(self, i):
        fi = i // self.n
        frames, mel = self._streams(fi)
        if len(frames) < V_FRAMES + 2 * MIN_SHIFT:
            v = np.zeros((V_FRAMES, V_SIZE, V_SIZE), np.float32)
            return v, np.full((1, A_MELS, A_FRAMES), np.log(1e-6), np.float32), 0.0
        start = random.randint(0, len(frames) - V_FRAMES - 1)
        vid = frames[start:start + V_FRAMES].astype(np.float32) / 127.5 - 1.0
        positive = random.random() < 0.5
        if positive:
            aud = audio_window(mel, start)
        elif random.random() < 0.75:                       # temporal shift, same clip
            shift = random.choice([-1, 1]) * random.randint(MIN_SHIFT, MIN_SHIFT + 25)
            other = min(max(start + shift, 0), max(len(frames) - V_FRAMES - 1, 0))
            aud = audio_window(mel, other)
        else:                                              # audio from another speaker
            fj = random.randrange(len(self.files))
            _, mel2 = self._streams(fj)
            aud = audio_window(mel2, random.randint(0, max(mel2.shape[1] - A_FRAMES, 0)))
        return vid, aud.astype(np.float32), float(positive)

