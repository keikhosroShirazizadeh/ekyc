"""Cheap 'same person across steps' check built from FaceMesh geometry.

This is a *consistency* signal, not face recognition. It catches an obvious swap
(someone else finishing the session), but it will not distinguish look-alikes.
For production, register a real embedding model through `set_matcher()`:

    from app.services import face_signature
    face_signature.set_matcher(my_arcface_matcher)   # (crop) -> np.ndarray
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

# landmark ids spanning the whole face; ratios between them are pose-tolerant
_IDS = [33, 133, 362, 263, 1, 61, 291, 199, 10, 152, 234, 454, 168, 6, 197, 195]
_matcher: Optional[Callable[[np.ndarray], np.ndarray]] = None


def set_matcher(fn: Callable[[np.ndarray], np.ndarray]) -> None:
    """Plug in a real face-embedding model (ArcFace, MobileFaceNet, ...)."""
    global _matcher
    _matcher = fn


def signature(landmarks: np.ndarray, face_crop: np.ndarray | None = None) -> list[float]:
    if _matcher is not None and face_crop is not None:
        v = np.asarray(_matcher(face_crop), dtype=np.float32).ravel()
        return (v / (np.linalg.norm(v) + 1e-6)).tolist()
    pts = np.asarray(landmarks, dtype=np.float32)[_IDS]
    scale = np.linalg.norm(pts[0] - pts[3]) + 1e-6      # inter-ocular distance
    centred = (pts - pts.mean(axis=0)) / scale
    d = []
    for i in range(len(centred)):
        for j in range(i + 1, len(centred)):
            d.append(float(np.linalg.norm(centred[i] - centred[j])))
    v = np.asarray(d, dtype=np.float32)
    return (v / (np.linalg.norm(v) + 1e-6)).tolist()


def similarity(a, b) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    va, vb = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(va @ vb / ((np.linalg.norm(va) * np.linalg.norm(vb)) + 1e-6))
