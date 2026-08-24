"""Detects the same media being submitted twice (across sessions or retries)."""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash(gray: np.ndarray) -> int:
    """64-bit DCT perceptual hash of a grayscale frame."""
    import cv2
    img = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(img)[:8, :8]
    flat = dct.flatten()[1:]
    bits = flat > np.median(flat)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class ReplayGuard:
    """In-memory by default; point `store` at Redis for multi-worker deployments."""

    def __init__(self, max_items: int = 5000, phash_distance: int = 6):
        self._exact: dict[str, str] = {}
        self._perceptual: list[tuple[int, str]] = []
        self._lock = threading.Lock()
        self.max_items = max_items
        self.distance = phash_distance

    def check_and_register(self, digest: str, hashes: list[int], owner: str) -> dict:
        with self._lock:
            if digest in self._exact and self._exact[digest] != owner:
                return {"duplicate": True, "kind": "exact",
                        "seen_in": self._exact[digest]}
            for h in hashes:
                for known, who in self._perceptual:
                    if who != owner and hamming(h, known) <= self.distance:
                        return {"duplicate": True, "kind": "perceptual", "seen_in": who}
            self._exact[digest] = owner
            self._perceptual.extend((h, owner) for h in hashes)
            if len(self._perceptual) > self.max_items:
                del self._perceptual[:len(self._perceptual) - self.max_items]
        return {"duplicate": False}
