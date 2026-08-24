"""Train the presentation-attack (anti-spoofing) model on your own images.

    python -m app.ml.antispoof.train \
        --data data/antispoof --epochs 30 --batch 64 --detect \
        --out app/ml/weights/antispoof_v1

Writes <out>.pt (checkpoint), <out>.onnx (runtime graph) and <out>.json (metrics
and the decision threshold picked at the requested false-accept rate).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import SpoofDataset
from .model import INPUT_SIZE, MiniFAS


def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            p = torch.softmax(model(x.to(device)), 1)[:, 1]
            probs.append(p.cpu().numpy())
            labels.append(y.numpy())
    if not probs:
        return np.array([]), np.array([])
    return np.concatenate(probs), np.concatenate(labels)


def threshold_at_far(probs, labels, far=0.01):
    """Smallest threshold whose false-accept rate on spoofs is <= far."""
    spoof = probs[labels == 0]
    if spoof.size == 0:
        return 0.5
    return float(np.quantile(spoof, 1.0 - far))


def threshold_at_eer(probs, labels):
    """Threshold where attacks accepted and live users rejected balance out.

    Use this when you have no policy number yet; use `--mode far` once the
    business has decided how many attacks per thousand it can tolerate.
    """
    live, spoof = probs[labels == 1], probs[labels == 0]
    if live.size == 0 or spoof.size == 0:
        return 0.5
    grid = np.unique(np.concatenate([live, spoof]))
    best, best_gap = 0.5, 1e9
    for t in grid:
        apcer = float((spoof >= t).mean())
        bpcer = float((live < t).mean())
        if abs(apcer - bpcer) < best_gap:
            best, best_gap = float(t), abs(apcer - bpcer)
    return best


def pick_threshold(probs, labels, mode: str, far: float):
    return threshold_at_eer(probs, labels) if mode == "eer" else threshold_at_far(probs, labels, far)


def metrics(probs, labels, thr):
    pred = (probs >= thr).astype(int)
    live, spoof = labels == 1, labels == 0
    apcer = float((probs[spoof] >= thr).mean()) if spoof.any() else 0.0   # spoof accepted
    bpcer = float((probs[live] < thr).mean()) if live.any() else 0.0      # live rejected
    return {"accuracy": float((pred == labels).mean()), "apcer": apcer,
            "bpcer": bpcer, "acer": (apcer + bpcer) / 2, "threshold": thr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/antispoof")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--detect", action="store_true", help="crop faces with MediaPipe first")
    ap.add_argument("--far", type=float, default=0.01, help="target false-accept rate")
    ap.add_argument("--mode", choices=["eer", "far"], default="eer",
                    help="how the decision threshold is chosen")
    ap.add_argument("--out", default="app/ml/weights/antispoof_v1")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(args.data)
    train_ds = SpoofDataset(root / "train", train=True, detect=args.detect)
    val_dir = root / "val"
    val_ds = SpoofDataset(val_dir, train=False, detect=args.detect) if val_dir.is_dir() else None
    print(f"train={len(train_ds)}  val={len(val_ds) if val_ds else 0}  device={device}")

    tl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    vl = DataLoader(val_ds, args.batch, num_workers=args.workers) if val_ds else None

    model = MiniFAS(width=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, epochs=args.epochs,
                                                steps_per_epoch=max(len(tl), 1))
    # spoofs are usually over-represented; weight the live class up a little
    n_live = sum(1 for _, y in train_ds.items if y == 1)
    n_spoof = max(len(train_ds) - n_live, 1)
    w = torch.tensor([1.0, n_spoof / max(n_live, 1)], dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

    best, report = 1e9, {}
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, tot, seen = time.time(), 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            seen += len(y)
        line = f"epoch {ep:3d}  loss {tot / max(seen, 1):.4f}  {time.time() - t0:.1f}s"
        if vl:
            p, l = evaluate(model, vl, device)
            thr = pick_threshold(p, l, args.mode, args.far)
            m = metrics(p, l, thr)
            line += f"  acc {m['accuracy']:.3f}  ACER {m['acer']:.3f}  thr {thr:.3f}"
            if m["acer"] < best:
                best, report = m["acer"], m
                save(model, args, m)
        print(line, flush=True)

    if not vl:
        p, l = evaluate(model, DataLoader(train_ds, args.batch), device)
        report = metrics(p, l, pick_threshold(p, l, args.mode, args.far))
        save(model, args, report)
    print("best:", json.dumps(report, indent=2))


def save(model, args, report) -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.save({"state_dict": model.state_dict(), "width": args.width,
                "input_size": INPUT_SIZE, "report": report}, out.with_suffix(".pt"))
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    _export_onnx(model.cpu(), (dummy,), out.with_suffix(".onnx"),
                 ["input"], ["logits"],
                 {"input": {0: "batch"}, "logits": {0: "batch"}})
    model.to(next(model.parameters()).device)
    out.with_suffix(".json").write_text(json.dumps(
        {"model": "MiniFAS", "input_size": INPUT_SIZE, "width": args.width,
         "classes": ["spoof", "live"], "threshold_mode": args.mode,
         **report}, indent=2), encoding="utf-8")


def _export_onnx(model, args, path, input_names, output_names, dynamic_axes):
    """Single-file ONNX export that works across torch 2.x exporter versions."""
    import torch
    kwargs = dict(input_names=input_names, output_names=output_names,
                  dynamic_axes=dynamic_axes, opset_version=17)
    try:
        torch.onnx.export(model, args, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, args, str(path), **kwargs)


if __name__ == "__main__":
    main()
