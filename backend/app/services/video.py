"""Frame sampling + container-level sanity checks for uploaded clips."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    index: int
    t: float
    image: np.ndarray


def probe(path: str | Path) -> dict:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration,size:stream=codec_type,codec_name,avg_frame_rate,width,height",
             "-of", "default=noprint_wrappers=1", str(path)],
            capture_output=True, text=True, timeout=30).stdout
    except Exception as exc:                                       # noqa: BLE001
        return {"error": str(exc)}
    info: dict = {"streams": []}
    cur: dict = {}
    for line in out.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k == "codec_type":
            cur = {"codec_type": v}
            info["streams"].append(cur)
        elif k in {"codec_name", "avg_frame_rate", "width", "height"} and cur:
            cur[k] = v
        else:
            info[k] = v
    info["has_audio"] = any(s.get("codec_type") == "audio" for s in info["streams"])
    info["has_video"] = any(s.get("codec_type") == "video" for s in info["streams"])
    try:
        info["duration"] = float(info.get("duration", 0) or 0)
    except ValueError:
        info["duration"] = 0.0
    return info


def sample_frames(path: str | Path, max_frames: int = 40,
                  every_n: int | None = None) -> list[Frame]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not (1 < fps < 240):
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    # spread the budget over the whole clip instead of stopping early
    step = every_n or (max(1, -(-total // max_frames)) if total else 2)
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, img = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(Frame(i, i / fps, img))
        i += 1
    cap.release()
    return frames


def cut_detection(frames: list[Frame], threshold: float = 0.55) -> dict:
    """Histogram-correlation drop between consecutive samples = likely splice."""
    if len(frames) < 3:
        return {"cuts": 0, "min_similarity": 1.0}
    sims = []
    prev = None
    for f in frames:
        hsv = cv2.cvtColor(cv2.resize(f.image, (160, 120)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev is not None:
            sims.append(float(cv2.compareHist(prev, hist, cv2.HISTCMP_CORREL)))
        prev = hist
    return {"cuts": int(sum(1 for s in sims if s < threshold)),
            "min_similarity": round(min(sims), 3) if sims else 1.0}
