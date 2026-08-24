"""Report where the two models stand, and recalibrate the PAD threshold.

    python scripts/evaluate_models.py --pad-data data/antispoof/val
    python scripts/evaluate_models.py --pad-data data/antispoof/val --set-threshold eer

The threshold lives in the weights' JSON file next to the ONNX graph, so
recalibrating never requires retraining or a code change.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
import sys
sys.path.insert(0, str(BACKEND))

from app.ml.antispoof.infer import AntiSpoofDetector      # noqa: E402
from app.ml.avsync.infer import AVSyncScorer              # noqa: E402
from app.ml.face import FaceAnalyzer                      # noqa: E402


def score_folder(det, root: Path, detect: bool):
    probs, labels = [], []
    fa = FaceAnalyzer(static=True) if detect else None
    for label, cls in ((1, "live"), (0, "spoof")):
        for p in sorted((root / cls).glob("**/*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if fa is not None:
                obs = fa.analyze(img)
                if obs.found:
                    img = fa.face_crop(img, obs)
            probs.append(float(det.score(np.stack([img]))[0]))
            labels.append(label)
    return np.array(probs), np.array(labels)


def report(probs, labels, thr):
    live, spoof = probs[labels == 1], probs[labels == 0]
    apcer = float((spoof >= thr).mean()) if spoof.size else 0.0
    bpcer = float((live < thr).mean()) if live.size else 0.0
    return {"threshold": round(thr, 4), "n_live": int(live.size), "n_spoof": int(spoof.size),
            "apcer": round(apcer, 4), "bpcer": round(bpcer, 4),
            "acer": round((apcer + bpcer) / 2, 4),
            "accuracy": round(float(((probs >= thr).astype(int) == labels).mean()), 4)}


def eer_threshold(probs, labels):
    live, spoof = probs[labels == 1], probs[labels == 0]
    best, gap = 0.5, 1e9
    for t in np.unique(probs):
        d = abs(float((spoof >= t).mean()) - float((live < t).mean()))
        if d < gap:
            best, gap = float(t), d
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad-data", default="data/antispoof/val")
    ap.add_argument("--pad-weights", default="backend/app/ml/weights/antispoof_v1.onnx")
    ap.add_argument("--detect", action="store_true", help="crop faces before scoring")
    ap.add_argument("--set-threshold", choices=["eer", "far"], default=None)
    ap.add_argument("--far", type=float, default=0.05)
    ap.add_argument("--sync-clip", default=None, help="optional video to sanity-check SyncLite")
    args = ap.parse_args()

    det = AntiSpoofDetector(ROOT / args.pad_weights)
    print(f"PAD model: {det.path.name}  loaded={det.available}  threshold={det.threshold}")
    data = ROOT / args.pad_data
    if det.available and data.is_dir():
        probs, labels = score_folder(det, data, args.detect)
        print("current :", json.dumps(report(probs, labels, det.threshold)))
        eer = eer_threshold(probs, labels)
        far = float(np.quantile(probs[labels == 0], 1 - args.far))
        print("at EER  :", json.dumps(report(probs, labels, eer)))
        print(f"at FAR={args.far}:", json.dumps(report(probs, labels, far)))
        if args.set_threshold:
            new = eer if args.set_threshold == "eer" else far
            meta_path = det.path.with_suffix(".json")
            meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
            meta.update(report(probs, labels, new))
            meta["threshold_mode"] = args.set_threshold
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"→ wrote threshold {new:.4f} to {meta_path.name}")

    if args.sync_clip:
        sc = AVSyncScorer(ROOT / "backend/app/ml/weights/avsync_v1.onnx")
        r = sc.score_video(args.sync_clip)
        r.pop("curve", None)
        print("SyncLite:", json.dumps(r))


if __name__ == "__main__":
    main()
