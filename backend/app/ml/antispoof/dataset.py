"""Dataset for PAD training.

Expected layout (works with CelebA-Spoof, CASIA-FASD, ROSE-Youtu, or your own):

    data/antispoof/
      train/live/*.jpg      real faces captured from a live person
      train/spoof/*.jpg     photos of photos, screen replays, masks, printouts
      val/live/*.jpg
      val/spoof/*.jpg

Images may be full frames or pre-cropped faces; set --detect to crop with MediaPipe.
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from .model import INPUT_SIZE

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _list(root: Path, cls: str) -> list[Path]:
    d = root / cls
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in EXTS) if d.is_dir() else []


class SpoofDataset(Dataset):
    def __init__(self, root: str | Path, train: bool = True, detect: bool = False,
                 size: int = INPUT_SIZE):
        root = Path(root)
        self.items = [(p, 1) for p in _list(root, "live")] + [(p, 0) for p in _list(root, "spoof")]
        if not self.items:
            raise FileNotFoundError(f"no images under {root}/live and {root}/spoof")
        self.train, self.size, self.detect = train, size, detect
        self._analyzer = None

    def __len__(self): return len(self.items)

    def _crop(self, img):
        if not self.detect:
            return img
        if self._analyzer is None:                  # lazily built per worker
            from ..face import FaceAnalyzer
            self._analyzer = FaceAnalyzer(static=True)
        obs = self._analyzer.analyze(img)
        return self._analyzer.face_crop(img, obs, self.size) if obs.found else img

    def _augment(self, img):
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
        if random.random() < 0.3:                    # recompression artefacts
            q = random.randint(30, 90)
            img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
        if random.random() < 0.3:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        if random.random() < 0.6:                    # illumination / colour jitter
            img = np.clip(img.astype(np.float32) * random.uniform(0.7, 1.3)
                          + random.uniform(-25, 25), 0, 255).astype(np.uint8)
        if random.random() < 0.3:                    # small affine
            h, w = img.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10),
                                        random.uniform(0.92, 1.08))
            img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        return img

    def __getitem__(self, i):
        path, label = self.items[i]
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            img = np.zeros((self.size, self.size, 3), np.uint8)
        img = self._crop(img)
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        if self.train:
            img = self._augment(img)
        x = img.astype(np.float32) / 127.5 - 1.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)), label
