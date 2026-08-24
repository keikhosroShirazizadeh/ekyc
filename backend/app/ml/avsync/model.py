"""SyncLite: a two-stream audio/visual synchronisation network (SyncNet-style).

Video stream: 5 consecutive grayscale mouth crops (64x64) = 0.2 s at 25 fps
Audio stream: log-mel patch (80 mels x 20 frames) = 0.2 s at 10 ms hop

Both streams are mapped to a 128-d unit sphere. Cosine similarity is turned into a
calibrated logit, so the same network gives you (a) an in-sync probability and
(b) an offset curve when you slide audio against video.

Why this detects a replayed / deep-faked answer: a genuine speaker's lip
movements and voice are correlated at ~40 ms resolution. A video played back to
the camera, a re-dubbed clip, or a lip-sync generator drifts, flattens, or
peaks at a non-zero offset on that curve.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

V_FRAMES = 5
V_SIZE = 64
A_MELS = 80
A_FRAMES = 20
EMBED = 128
FPS = 25


def _conv(cin, cout, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _conv(V_FRAMES, 32, 5, 2, 2),   # 32
            _conv(32, 64, 3, 2, 1),         # 16
            _conv(64, 64),
            _conv(64, 128, 3, 2, 1),        # 8
            _conv(128, 256, 3, 2, 1),       # 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, EMBED),
        )

    def forward(self, x): return F.normalize(self.net(x), dim=1)


class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            _conv(1, 32, 3, (2, 1), 1),     # 40 x 20
            _conv(32, 64, 3, 2, 1),         # 20 x 10
            _conv(64, 64),
            _conv(64, 128, 3, 2, 1),        # 10 x 5
            _conv(128, 256, 3, 2, 1),       # 5 x 3
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, EMBED),
        )

    def forward(self, x): return F.normalize(self.net(x), dim=1)


class SyncLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.video = VideoEncoder()
        self.audio = AudioEncoder()
        self.scale = nn.Parameter(torch.tensor(8.0))
        self.bias = nn.Parameter(torch.tensor(-2.0))

    def embed(self, v, a): return self.video(v), self.audio(a)

    def forward(self, v, a):
        ev, ea = self.embed(v, a)
        return self.scale * (ev * ea).sum(1) + self.bias      # logit, BCEWithLogits
