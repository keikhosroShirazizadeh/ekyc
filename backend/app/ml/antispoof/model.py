"""MiniFAS: a small depthwise-separable CNN for presentation-attack detection.

Input : 96x96 BGR face crop, normalised to [-1, 1]
Output: 2 logits -> [spoof, live]
~0.35 M parameters, ~25 ms/frame on one CPU core.
"""
from __future__ import annotations

import torch
import torch.nn as nn

INPUT_SIZE = 96
CLASSES = ["spoof", "live"]


class SepConv(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
            nn.BatchNorm2d(cin), nn.ReLU6(inplace=True),
            nn.Conv2d(cin, cout, 1, 1, 0, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU6(inplace=True),
        )

    def forward(self, x): return self.block(x)


class MiniFAS(nn.Module):
    def __init__(self, width: float = 1.0, dropout: float = 0.2):
        super().__init__()
        c = lambda n: max(8, int(n * width))
        self.stem = nn.Sequential(
            nn.Conv2d(3, c(32), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(32)), nn.ReLU6(inplace=True),
        )
        self.body = nn.Sequential(
            SepConv(c(32), c(64), 2),      # 24
            SepConv(c(64), c(64), 1),
            SepConv(c(64), c(128), 2),     # 12
            SepConv(c(128), c(128), 1),
            SepConv(c(128), c(256), 2),    # 6
            SepConv(c(256), c(256), 1),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(c(256), 2),
        )

    def forward(self, x): return self.head(self.body(self.stem(x)))


def preprocess(bgr_uint8):
    """numpy HWC uint8 -> torch NCHW float. Shared by training and inference."""
    import numpy as np
    x = bgr_uint8.astype("float32") / 127.5 - 1.0
    if x.ndim == 3:
        x = x[None]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
