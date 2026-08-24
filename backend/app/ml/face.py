"""MediaPipe FaceMesh wrapper: detection, head pose, crops, blink & motion cues."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

try:                                                 # legacy solutions API (<= 0.10.x)
    import mediapipe as mp
    _MP_OK = hasattr(mp, "solutions")
except Exception:                                    # pragma: no cover
    mp = None
    _MP_OK = False

# FaceMesh landmark ids used for the 3D-2D correspondence in solvePnP.
_PNP_IDS = [1, 152, 33, 263, 61, 291]
_MODEL_3D = np.array([
    [0.0, 0.0, 0.0],           # nose tip
    [0.0, -63.6, -12.5],       # chin
    [-43.3, 32.7, -26.0],      # left eye outer corner
    [43.3, 32.7, -26.0],       # right eye outer corner
    [-28.9, -28.9, -24.1],     # left mouth corner
    [28.9, -28.9, -24.1],      # right mouth corner
], dtype=np.float64)

_LEFT_EYE = [33, 160, 158, 133, 153, 144]
_RIGHT_EYE = [362, 385, 387, 263, 373, 380]
_MOUTH = [61, 291, 0, 17, 13, 14, 78, 308]


@dataclass
class FaceObs:
    """Everything one frame tells us about the face."""
    found: bool
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)     # x, y, w, h
    yaw: float = 0.0                                    # degrees, + = turned to user's left
    pitch: float = 0.0
    roll: float = 0.0
    ear: float = 0.0                                    # eye aspect ratio (blink cue)
    mouth_open: float = 0.0                             # normalised lip gap
    landmarks: Optional[np.ndarray] = None              # (468, 2) pixels
    quality: dict = field(default_factory=dict)


def _wrap(deg: float) -> float:
    """Fold an angle into [-90, 90] so a flipped solvePnP branch stays comparable."""
    deg = ((deg + 180.0) % 360.0) - 180.0
    if deg > 90:
        deg -= 180
    elif deg < -90:
        deg += 180
    return deg


def _ear(pts: np.ndarray) -> float:
    a = np.linalg.norm(pts[1] - pts[5])
    b = np.linalg.norm(pts[2] - pts[4])
    c = np.linalg.norm(pts[0] - pts[3]) + 1e-6
    return float((a + b) / (2.0 * c))


class FaceAnalyzer:
    """Thin, reusable wrapper. One instance per worker (MediaPipe is not thread safe)."""

    backend = "mediapipe"

    def __init__(self, static: bool = False, max_faces: int = 1):
        if not _MP_OK:
            self.backend = "haar"
            self._mesh = None
            self._fallback = _HaarFallback()
            return
        self._fallback = None
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=static, max_num_faces=max_faces,
            refine_landmarks=False, min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self) -> None:
        if self._mesh is not None:
            self._mesh.close()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()

    def analyze(self, bgr: np.ndarray) -> FaceObs:
        if self._mesh is None:
            return self._fallback.analyze(bgr, self._frame_quality)
        h, w = bgr.shape[:2]
        res = self._mesh.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return FaceObs(found=False, quality=self._frame_quality(bgr))
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        bbox = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

        image_pts = pts[_PNP_IDS].astype(np.float64)
        f = float(w)
        cam = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, _tvec = cv2.solvePnP(_MODEL_3D, image_pts, cam, np.zeros((4, 1)),
                                       flags=cv2.SOLVEPNP_ITERATIVE)
        pitch = roll = 0.0
        if ok:
            rmat, _ = cv2.Rodrigues(rvec)
            sy = float(np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2))
            pitch = _wrap(float(np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2]))))
            roll = _wrap(float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0]))))

        # Yaw from a landmark ratio rather than solvePnP: monotonic, sign-stable
        # across cameras, and unaffected by the y-axis convention of the 3D model.
        # Positive = the person turned towards their own left.
        nose = pts[1]
        d_img_left = float(np.linalg.norm(nose - pts[234]))    # subject's right cheek
        d_img_right = float(np.linalg.norm(nose - pts[454]))   # subject's left cheek
        yaw = 90.0 * (d_img_right - d_img_left) / (d_img_right + d_img_left + 1e-6)
        yaw = float(np.clip(yaw, -90.0, 90.0))

        ear = (_ear(pts[_LEFT_EYE]) + _ear(pts[_RIGHT_EYE])) / 2.0
        lip_gap = float(np.linalg.norm(pts[13] - pts[14]))
        face_h = max(bbox[3], 1)
        return FaceObs(True, bbox, yaw, pitch, roll, ear, lip_gap / face_h, pts,
                       self._frame_quality(bgr, bbox))

    @staticmethod
    def _frame_quality(bgr: np.ndarray, bbox: tuple | None = None) -> dict:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if bbox and bbox[2] > 4 and bbox[3] > 4:
            x, y, w, h = bbox
            gray = gray[max(y, 0):y + h, max(x, 0):x + w]
        if gray.size == 0:
            return {"sharpness": 0.0, "brightness": 0.0}
        return {
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness": float(gray.mean()),
        }

    @staticmethod
    def face_crop(bgr: np.ndarray, obs: FaceObs, size: int = 96, margin: float = 0.35) -> np.ndarray:
        x, y, w, h = obs.bbox
        cx, cy = x + w / 2, y + h / 2
        side = max(w, h) * (1 + margin)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        x1, y1 = int(cx + side / 2), int(cy + side / 2)
        pad = max(0, -x0, -y0, x1 - bgr.shape[1], y1 - bgr.shape[0])
        img = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else bgr
        crop = img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
        if crop.size == 0:
            crop = bgr
        return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

    @staticmethod
    def mouth_crop(bgr: np.ndarray, obs: FaceObs, size: int = 64) -> np.ndarray:
        """Grayscale, scale-normalised mouth ROI used by the A/V sync model."""
        if obs.landmarks is None:
            return np.zeros((size, size), dtype=np.uint8)
        pts = obs.landmarks[_MOUTH]
        cx, cy = pts.mean(axis=0)
        side = max(obs.bbox[3] * 0.42, 24.0)
        x0, y0 = int(cx - side / 2), int(cy - side / 2)
        x1, y1 = int(cx + side / 2), int(cy + side / 2)
        h, w = bgr.shape[:2]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        roi = bgr[y0:y1, x0:x1]
        if roi.size == 0:
            return np.zeros((size, size), dtype=np.uint8)
        return cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (size, size),
                          interpolation=cv2.INTER_AREA)


class _HaarFallback:
    """Degraded landmark-free mode for environments without MediaPipe solutions.

    Uses the Haar cascades bundled with OpenCV. Accuracy is far lower: use it to
    keep a deployment alive, not as the intended configuration. `/api/v1/health`
    reports which backend is active.
    """

    def __init__(self):
        base = cv2.data.haarcascades
        self.face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        self.eyes = cv2.CascadeClassifier(base + "haarcascade_eye.xml")

    def analyze(self, bgr: np.ndarray, quality_fn) -> FaceObs:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face.detectMultiScale(gray, 1.15, 5, minSize=(80, 80))
        if len(faces) == 0:
            return FaceObs(found=False, quality=quality_fn(bgr))
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi = gray[y:y + h, x:x + w]
        eyes = sorted(self.eyes.detectMultiScale(roi, 1.1, 6,
                                                 minSize=(int(w * 0.12),) * 2),
                      key=lambda e: e[0])[:2]
        if len(eyes) == 2:
            centres = [(x + ex + ew / 2, y + ey + eh / 2) for ex, ey, ew, eh in eyes]
            mid_x = (centres[0][0] + centres[1][0]) / 2
        else:
            mid_x = x + w / 2
        # eye midpoint drifting off the face-box centre approximates yaw
        yaw = float(np.clip((mid_x - (x + w / 2)) / (w / 2) * 70.0, -90, 90))
        pts = np.zeros((468, 2), dtype=np.float32)
        pts[:] = (x + w / 2, y + h / 2)
        pts[1] = (x + w / 2, y + h * 0.55)             # nose tip
        pts[234], pts[454] = (x, y + h * 0.55), (x + w, y + h * 0.55)
        pts[13] = (x + w / 2, y + h * 0.74)            # upper lip
        pts[14] = (x + w / 2, y + h * 0.78)            # lower lip
        pts[61], pts[291] = (x + w * 0.35, y + h * 0.76), (x + w * 0.65, y + h * 0.76)
        pts[0], pts[17] = (x + w / 2, y + h * 0.70), (x + w / 2, y + h * 0.84)
        pts[78], pts[308] = pts[61], pts[291]
        return FaceObs(True, (int(x), int(y), int(w), int(h)), yaw, 0.0, 0.0,
                       0.25, 0.03, pts, quality_fn(bgr, (x, y, w, h)))
