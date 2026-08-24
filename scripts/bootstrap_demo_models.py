"""Regenerate the synthetic corpus and retrain both demo checkpoints.

    python scripts/bootstrap_demo_models.py --pad 700 --clips 48 --epochs 26 12

Use this to reproduce the shipped weights, or as a template for the real thing:
swap `data/antispoof` and `data/avsync` for genuine captures and run the two
training modules directly (see docs/TRAINING.md).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pad", type=int, default=700, help="live/spoof images per split")
    ap.add_argument("--clips", type=int, default=48, help="talking-head clips")
    ap.add_argument("--epochs", type=int, nargs=2, default=[26, 10],
                    metavar=("PAD", "SYNC"))
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    import synthetic

    if not args.skip_data:
        print("→ rendering presentation-attack images")
        print(synthetic.make_pad_dataset(ROOT / "data/antispoof", args.pad, args.pad // 4))
        print("→ rendering talking-head clips")
        for split, n in (("train", args.clips), ("val", max(args.clips // 5, 4))):
            d = ROOT / f"data/avsync/{split}"
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                synthetic.make_talking_clip(d / f"clip_{i:03d}.mp4", 4.0, 256,
                                            seed=(1000 if split == "val" else 0) + i)
        print("→ adding video-domain face crops to the PAD corpus")
        for split in ("train", "val"):
            print(split, synthetic.make_pad_from_clips(
                ROOT / f"data/avsync/{split}", ROOT / "data/antispoof", split,
                per_clip=16, seed=5))

    backend = ROOT / "backend"
    run = lambda cmd: subprocess.run(cmd, cwd=backend, check=True)
    print("→ training MiniFAS (presentation-attack detection)")
    run([sys.executable, "-m", "app.ml.antispoof.train", "--data", "../data/antispoof",
         "--epochs", str(args.epochs[0]), "--workers", "1", "--far", "0.05"])
    print("→ training SyncLite (audio/visual sync)")
    run([sys.executable, "-m", "app.ml.avsync.train", "--data", "../data/avsync/train",
         "--val", "../data/avsync/val", "--cache", "../.cache/avsync",
         "--epochs", str(args.epochs[1]), "--per-video", "40"])
    print("done - weights are in backend/app/ml/weights/")


if __name__ == "__main__":
    main()
