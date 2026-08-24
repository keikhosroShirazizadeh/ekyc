"""Serving-time A/V sync scoring: onnxruntime + numpy, no torch."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..avstream import A_FRAMES, A_MELS, FPS, V_SIZE, audio_window, extract_streams

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
V_FRAMES = 5
SEARCH = 12          # +/- frames (~0.48 s) scanned for the best offset


class AVSyncScorer:
    def __init__(self, onnx_path: str | Path | None = None):
        self.path = Path(onnx_path or WEIGHTS / "avsync_v1.onnx")
        meta = self.path.with_suffix(".json")
        self.meta = json.loads(meta.read_text("utf-8")) if meta.exists() else {}
        self.scale = float(self.meta.get("scale", 8.0))
        self.bias = float(self.meta.get("bias", -2.0))
        self.prob_thr = float(self.meta.get("sync_prob_threshold", 0.55))
        self.conf_thr = float(self.meta.get("confidence_threshold", 0.20))
        self.max_offset = int(self.meta.get("max_offset_frames", 2))
        self.available = self.path.exists()
        self._sess = None
        if self.available:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            self._sess = ort.InferenceSession(str(self.path), so,
                                              providers=["CPUExecutionProvider"])

    # ---------------------------------------------------------------- helpers
    def _video_embed(self, video: np.ndarray) -> np.ndarray:
        # onnxruntime prunes the unused branch, so the dummy costs nothing
        dummy = np.zeros((1, 1, A_MELS, A_FRAMES), np.float32)
        return self._sess.run(["v_embed"], {"video": video, "audio": dummy})[0]

    def _audio_embed(self, audio: np.ndarray) -> np.ndarray:
        dummy = np.zeros((1, V_FRAMES, V_SIZE, V_SIZE), np.float32)
        return self._sess.run(["a_embed"], {"video": dummy, "audio": audio})[0]

    def score_streams(self, frames: np.ndarray, mel: np.ndarray, stride: int = 2) -> dict:
        """frames (T,64,64) uint8 @25fps, mel (80, ~4T). -> offset curve + verdict."""
        if not self.available:
            return {"available": False}
        n = len(frames)
        if n < V_FRAMES + 2 * SEARCH or mel.shape[1] < A_FRAMES:
            return {"available": True, "passed": False, "reason": "clip_too_short",
                    "duration_s": round(n / FPS, 2)}

        starts = list(range(SEARCH, n - V_FRAMES - SEARCH, stride))
        vid = np.stack([frames[s:s + V_FRAMES] for s in starts]).astype(np.float32) / 127.5 - 1.0

        offsets = list(range(-SEARCH, SEARCH + 1))
        aud = np.stack([audio_window(mel, s + o) for o in offsets
                        for s in starts]).astype(np.float32)

        v_emb = self._video_embed(vid)
        a_emb = self._audio_embed(aud).reshape(len(offsets), len(starts), -1)

        sims = np.einsum("nd,ond->on", v_emb, a_emb)          # (offsets, windows)
        curve = sims.mean(axis=1)
        best_i = int(np.argmax(curve))
        best_off = offsets[best_i]
        confidence = float(curve[best_i] - np.median(curve))
        zero_i = offsets.index(0)
        prob = float(1 / (1 + np.exp(-(self.scale * curve[zero_i] + self.bias))))
        per_window = 1 / (1 + np.exp(-(self.scale * sims[zero_i] + self.bias)))

        passed = bool(prob >= self.prob_thr and confidence >= self.conf_thr
                      and abs(best_off) <= self.max_offset)
        return {
            "available": True,
            "passed": passed,
            "sync_probability": round(prob, 4),
            "confidence": round(confidence, 4),
            "offset_frames": best_off,
            "offset_ms": int(round(best_off * 1000 / FPS)),
            "windows": len(starts),
            "in_sync_ratio": round(float((per_window >= self.prob_thr).mean()), 3),
            "curve": [round(float(c), 4) for c in curve],
            "thresholds": {"probability": self.prob_thr, "confidence": self.conf_thr,
                           "max_offset_frames": self.max_offset},
        }

    def score_video(self, video_path: str | Path, with_stats: bool = False):
        out = extract_streams(video_path, with_stats=with_stats)
        frames, mel = out[0], out[1]
        result = self.score_streams(frames, mel)
        return (result, out[2]) if with_stats else result
