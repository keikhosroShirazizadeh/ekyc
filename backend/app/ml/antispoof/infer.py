"""Runtime for the PAD model. Uses onnxruntime; torch is never imported at serving time."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


class AntiSpoofDetector:
    def __init__(self, onnx_path: str | Path | None = None, threshold: float | None = None):
        self.path = Path(onnx_path or WEIGHTS / "antispoof_v1.onnx")
        meta_path = self.path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        self.input_size = int(self.meta.get("input_size", 96))
        self.threshold = float(threshold if threshold is not None
                               else self.meta.get("threshold", 0.5))
        self.available = self.path.exists()
        self._sess = None
        if self.available:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self._sess = ort.InferenceSession(str(self.path), so, providers=["CPUExecutionProvider"])

    def score(self, face_crops: np.ndarray | list) -> np.ndarray:
        """face_crops: (N, S, S, 3) BGR uint8 -> liveness probability per crop."""
        if not self.available:
            return np.full(len(face_crops), float("nan"), dtype=np.float32)
        import cv2
        batch = []
        for img in face_crops:
            if img.shape[0] != self.input_size or img.shape[1] != self.input_size:
                img = cv2.resize(img, (self.input_size, self.input_size))
            batch.append(img.astype(np.float32) / 127.5 - 1.0)
        x = np.ascontiguousarray(np.stack(batch).transpose(0, 3, 1, 2))
        logits = self._sess.run(None, {"input": x})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, 1].astype(np.float32)

    def verdict(self, face_crops, quantile: float = 0.5) -> dict:
        """Aggregate per-frame scores into one decision.

        `quantile` trades the two error types against each other. A still image
        has a single score, so it is irrelevant there. On video, motion blur
        drags individual frames down while a genuine replay attack is spoofed in
        *every* frame - so a central statistic (0.4-0.5) rejects attacks without
        punishing a live user for two bad frames. Lower it to catch attacks that
        only reveal themselves briefly, at the cost of more false rejections.
        """
        s = self.score(face_crops)
        if np.isnan(s).all():
            return {"available": False, "live_score": None, "passed": None,
                    "threshold": self.threshold}
        agg = float(np.quantile(s, quantile))
        return {"available": True, "live_score": round(agg, 4),
                "min": round(float(s.min()), 4), "mean": round(float(s.mean()), 4),
                "passed": agg >= self.threshold, "threshold": self.threshold,
                "quantile": quantile, "frames": int(len(s))}
