"""Procedural audio/video used to bootstrap the shipped demo weights and tests.

This is *not* a substitute for real data. It contains the physical cues the two
models are meant to key on - screen/print artefacts for the PAD model, and
mouth-opening / acoustic-energy correlation for the sync model - so the shipped
checkpoints behave sensibly out of the box and every test can run offline.
Retrain on genuine captures before going anywhere near production.
"""
from __future__ import annotations

import math
import random
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

SR = 16000
FPS = 25


# --------------------------------------------------------------------- faces
def render_face(size: int = 160, yaw: float = 0.0, mouth: float = 0.15,
                rng: random.Random | None = None, seed_style: dict | None = None) -> np.ndarray:
    rng = rng or random.Random()
    nprng = np.random.default_rng(rng.randrange(2 ** 32))   # noise follows the seed too
    st = seed_style or {
        "skin": (rng.randint(150, 200), rng.randint(165, 205), rng.randint(190, 235)),
        "bg": (rng.randint(60, 210), rng.randint(60, 210), rng.randint(60, 210)),
        "hair": (rng.randint(20, 70),) * 3,
        "fw": rng.uniform(0.26, 0.31), "fh": rng.uniform(0.33, 0.39),
        "light": rng.uniform(0.85, 1.15),
    }
    w = h = size
    img = np.full((h, w, 3), st["bg"], np.uint8)
    cx, cy = w / 2 + yaw * w / 260, h / 2
    fw, fh = w * st["fw"], h * st["fh"]
    cv2.ellipse(img, (int(cx), int(cy)), (int(fw), int(fh)), 0, 0, 360, st["skin"], -1)
    cv2.ellipse(img, (int(cx), int(cy - fh * 0.78)), (int(fw * 1.06), int(fh * 0.46)),
                0, 180, 360, st["hair"], -1)
    for s in (-1, 1):
        ex = cx + s * fw * 0.42 - yaw * w / 520
        ey = cy - fh * 0.2
        cv2.ellipse(img, (int(ex), int(ey)), (int(fw * 0.17), int(fh * 0.09)), 0, 0, 360,
                    (248, 248, 248), -1)
        cv2.circle(img, (int(ex), int(ey)), max(2, int(fw * 0.07)), (35, 35, 40), -1)
        cv2.ellipse(img, (int(ex), int(ey - fh * 0.18)), (int(fw * 0.2), int(fh * 0.05)),
                    0, 180, 360, st["hair"], max(1, int(size / 90)))
    cv2.line(img, (int(cx), int(cy - fh * 0.05)),
             (int(cx - yaw * w / 900), int(cy + fh * 0.18)),
             tuple(int(c * 0.85) for c in st["skin"]), max(1, int(size / 100)))
    open_px = max(2, int(fh * 0.05 + mouth * fh * 0.3))
    cv2.ellipse(img, (int(cx), int(cy + fh * 0.45)), (int(fw * 0.3), open_px), 0, 0, 360,
                (85, 75, 105), -1)
    # gentle directional light + sensor noise: the "live camera" signature
    ramp = np.linspace(0.92, 1.08, w, dtype=np.float32)[None, :, None] * st["light"]
    img = np.clip(img.astype(np.float32) * ramp, 0, 255)
    img = np.clip(img + nprng.normal(0, 2.5, img.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0)


def spoof_transform(img: np.ndarray, kind: str | None = None,
                    rng: random.Random | None = None) -> np.ndarray:
    """Re-capture artefacts: screen replay, printed photo, or a phone held up."""
    rng = rng or random.Random()
    nprng = np.random.default_rng(rng.randrange(2 ** 32))
    kind = kind or rng.choice(["screen", "print", "bezel"])
    h, w = img.shape[:2]
    out = img.astype(np.float32)

    if kind in {"screen", "bezel"}:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        period = rng.uniform(2.2, 4.5)
        angle = rng.uniform(0, math.pi)
        moire = np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * 2 * math.pi / period)
        out += (moire * rng.uniform(4, 12))[:, :, None]
        glare = np.exp(-(((xx - rng.uniform(0, w)) ** 2 + (yy - rng.uniform(0, h)) ** 2)
                         / (2 * (w * rng.uniform(0.18, 0.4)) ** 2)))
        out += (glare * rng.uniform(20, 60))[:, :, None]
        out = out * rng.uniform(0.78, 0.92) + rng.uniform(8, 26)      # display gamma
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= rng.uniform(0.65, 0.9)                         # narrower gamut
        out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if kind == "print":
        paper = nprng.normal(0, 6, (h, w, 1)).astype(np.float32)
        out = out * rng.uniform(0.85, 0.95) + paper + rng.uniform(5, 20)
        out = cv2.GaussianBlur(out, (5, 5), rng.uniform(0.8, 1.6))
        out[..., 0] *= rng.uniform(0.9, 1.0)                          # ink colour cast
    if kind == "bezel":
        m = int(min(h, w) * rng.uniform(0.04, 0.1))
        out[:m], out[-m:], out[:, :m], out[:, -m:] = 18, 18, 18, 18

    out = np.clip(out, 0, 255).astype(np.uint8)
    q = rng.randint(28, 70)
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return out


def codec_degrade(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Cheap stand-in for H.264/WebM compression on a genuine live capture.

    Without this in the *live* class, the model learns 'compressed == spoof' and
    then rejects every real video frame. Real captures are compressed too; only
    the display/print artefacts should distinguish an attack.
    """
    h, w = img.shape[:2]
    f = rng.uniform(0.5, 0.8)
    small = cv2.resize(img, (max(int(w * f), 32), max(int(h * f), 32)),
                       interpolation=cv2.INTER_AREA)
    q = rng.randint(30, 70)
    small = cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def make_pad_dataset(root: str | Path, n_train: int = 600, n_val: int = 150,
                     size: int = 160, seed: int = 7, detect_crop: bool = True) -> dict:
    """Render live/spoof pairs.

    With `detect_crop` the saved image is the MediaPipe face crop - exactly what
    the detector sees at serving time - so training and inference share a domain.
    """
    root = Path(root)
    rng = random.Random(seed)
    counts = {}
    analyzer = None
    if detect_crop:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
        from app.ml.face import FaceAnalyzer
        analyzer = FaceAnalyzer(static=True)
    for split, n in (("train", n_train), ("val", n_val)):
        for cls in ("live", "spoof"):
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                canvas = 320 if detect_crop else size
                # cover the full pose range the liveness step will feed the model
                img = render_face(canvas, yaw=rng.uniform(-60, 60),
                                  mouth=rng.uniform(0, 0.6), rng=rng)
                if cls == "spoof":
                    img = spoof_transform(img, rng=rng)
                else:
                    # live frames arrive through a video codec too: teach the model
                    # that compression noise on its own is not an attack cue
                    if rng.random() < 0.6:
                        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.9))
                    q = rng.randint(35, 96)
                    img = cv2.imdecode(cv2.imencode(".jpg", img,
                                                    [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
                if analyzer is not None:
                    obs = analyzer.analyze(img)
                    if not obs.found:
                        continue
                    img = analyzer.face_crop(img, obs, size)
                cv2.imwrite(str(d / f"{cls}_{i:05d}.jpg"), img)
            counts[f"{split}/{cls}"] = len(list(d.glob("*.jpg")))
    if analyzer is not None:
        analyzer.close()
    return counts


# --------------------------------------------------------------------- speech
def speech_envelope(duration: float, fps: int = FPS, rng: random.Random | None = None):
    """Syllable-rate amplitude envelope sampled at video rate."""
    rng = rng or random.Random()
    n = int(duration * fps)
    t = np.arange(n) / fps
    env = np.zeros(n, dtype=np.float32)
    pos = rng.uniform(0.1, 0.4)
    while pos < duration:
        width = rng.uniform(0.05, 0.13)
        env += np.exp(-0.5 * ((t - pos) / width) ** 2) * rng.uniform(0.5, 1.0)
        pos += rng.uniform(0.16, 0.34)
        if rng.random() < 0.12:
            pos += rng.uniform(0.25, 0.6)                    # breath / pause
    return np.clip(env, 0, 1.2)


def synth_speech(env: np.ndarray, sr: int = SR, fps: int = FPS,
                 rng: random.Random | None = None) -> np.ndarray:
    rng = rng or random.Random()
    nprng = np.random.default_rng(rng.randrange(2 ** 32))
    n = int(len(env) / fps * sr)
    t = np.arange(n) / sr
    amp = np.interp(t, np.arange(len(env)) / fps, env)
    f0 = rng.uniform(95, 190)
    sig = np.zeros(n, dtype=np.float32)
    for k, gain in enumerate([1.0, 0.6, 0.35, 0.22, 0.14], start=1):
        sig += gain * np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28))
    sig += 0.35 * nprng.normal(0, 1, n) * (amp > 0.35)   # fricative energy
    sig *= amp
    sig += nprng.normal(0, 0.004, n)                     # room noise
    return (sig / (np.abs(sig).max() + 1e-6) * 0.85).astype(np.float32)


def write_wav(path: str | Path, wav: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes())


def make_talking_clip(out_path: str | Path, duration: float = 4.0, size: int = 320,
                      audio_shift_s: float = 0.0, yaw_track: bool = False,
                      seed: int | None = None, spoof: bool = False) -> Path:
    """Render a talking head whose mouth follows the audio envelope.

    audio_shift_s > 0 desynchronises the streams - handy for testing that the
    sync model actually rejects a re-dubbed clip.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    env = speech_envelope(duration, FPS, rng)
    audio_env = np.roll(env, int(audio_shift_s * FPS)) if audio_shift_s else env
    wav = synth_speech(audio_env, SR, FPS, rng)

    style = {"skin": (rng.randint(150, 200), rng.randint(165, 205), rng.randint(190, 235)),
             "bg": (rng.randint(70, 200),) * 3, "hair": (rng.randint(20, 70),) * 3,
             "fw": rng.uniform(0.26, 0.31), "fh": rng.uniform(0.33, 0.39),
             "light": rng.uniform(0.9, 1.1)}
    tmp_v = out_path.with_suffix(".silent.mp4")
    tmp_a = out_path.with_suffix(".wav")
    vw = cv2.VideoWriter(str(tmp_v), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (size, size))
    for i, m in enumerate(env):
        yaw = 45 * math.sin(2 * math.pi * i / len(env)) if yaw_track else rng.uniform(-3, 3)
        frame = render_face(size, yaw=yaw, mouth=float(m), rng=rng, seed_style=style)
        vw.write(spoof_transform(frame, "screen", rng) if spoof else frame)
    vw.release()
    write_wav(tmp_a, wav)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_v), "-i", str(tmp_a),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                    str(out_path)], check=True, timeout=180)
    tmp_v.unlink(missing_ok=True)
    tmp_a.unlink(missing_ok=True)
    return out_path


def make_head_turn_clip(out_path: str | Path, sequence: list[str], duration: float = 5.0,
                        size: int = 320, seed: int | None = None) -> Path:
    """Head turning to the requested sides, in order - for testing step 2."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    n = int(duration * FPS)
    style = {"skin": (185, 195, 220), "bg": (120, 120, 120), "hair": (40, 40, 40),
             "fw": 0.29, "fh": 0.36, "light": 1.0}
    hold = n // (len(sequence) * 2 + 1)
    track: list[float] = []
    for move in sequence:
        target = 70.0 if move == "left" else -70.0
        track += list(np.linspace(0, target, hold)) + list(np.full(hold // 2, target))
        track += list(np.linspace(target, 0, hold))
    track += [0.0] * max(n - len(track), 1)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (size, size))
    for yaw in track[:n]:
        vw.write(render_face(size, yaw=float(yaw), mouth=rng.uniform(0, 0.1),
                             rng=rng, seed_style=style))
    vw.release()
    return out_path


def make_pad_from_clips(clip_dir: str | Path, out_root: str | Path, split: str = "train",
                        per_clip: int = 16, seed: int = 0) -> dict:
    """Add video-domain examples to the PAD corpus.

    Stills alone teach the model the wrong lesson: at serving time it sees
    MediaPipe face crops taken from an H.264 stream, with motion blur and codec
    blocking. These samples come from exactly that pipeline - the live class is
    the crop itself, the spoof class is the same crop pushed through a display.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
    from app.ml.face import FaceAnalyzer
    from app.services.video import sample_frames

    clip_dir, out_root = Path(clip_dir), Path(out_root)
    rng = random.Random(seed)
    live_dir = out_root / split / "live"
    spoof_dir = out_root / split / "spoof"
    live_dir.mkdir(parents=True, exist_ok=True)
    spoof_dir.mkdir(parents=True, exist_ok=True)

    n = {"live": 0, "spoof": 0}
    with FaceAnalyzer() as fa:
        for clip in sorted(clip_dir.glob("*.mp4")):
            for f in sample_frames(clip, max_frames=per_clip):
                obs = fa.analyze(f.image)
                if not obs.found or abs(obs.yaw) > 30:
                    continue
                crop = fa.face_crop(f.image, obs, 160)
                cv2.imwrite(str(live_dir / f"vid_{clip.stem}_{f.index:04d}.jpg"), crop)
                n["live"] += 1
                cv2.imwrite(str(spoof_dir / f"vid_{clip.stem}_{f.index:04d}.jpg"),
                            spoof_transform(crop, rng=rng))
                n["spoof"] += 1
    return n
