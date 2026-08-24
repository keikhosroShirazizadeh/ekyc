"""Step 1 - selfie capture with presentation-attack detection."""
from __future__ import annotations

import numpy as np

from ...ml.face import FaceAnalyzer
from ...services import face_signature
from ..base import Step, StepResult, Submission
from ..registry import step


@step("face_capture")
class FaceCaptureStep(Step):
    title = "عکس چهره"
    description = "به دوربین نگاه کنید و یک عکس واضح از چهره خود بگیرید."
    accepts = "multipart"

    def manifest(self, session) -> dict:
        return {
            "min_face_ratio": self.p("min_face_ratio", 0.18),
            "min_sharpness": self.p("min_sharpness", 25.0),
            "capture": "image",
            "guidance": self.p("guidance", [
                "نور کافی روبه‌روی صورت باشد",
                "عینک آفتابی، ماسک و کلاه بردارید",
                "دوربین را مستقیم نگه دارید",
            ]),
        }

    def run(self, session, submission: Submission) -> StepResult:
        import cv2

        path = submission.file("image", "file", "selfie")
        if path is None:
            return StepResult(False, 0.0, ["missing_image"])
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return StepResult(False, 0.0, ["unreadable_image"])

        with FaceAnalyzer(static=True, max_faces=2) as fa:
            obs = fa.analyze(img)
            if not obs.found:
                return StepResult(False, 0.0, ["no_face_detected"],
                                  {"quality": obs.quality})
            crop = fa.face_crop(img, obs)

        h, w = img.shape[:2]
        face_ratio = (obs.bbox[2] * obs.bbox[3]) / float(w * h)
        sharpness = obs.quality.get("sharpness", 0.0)
        brightness = obs.quality.get("brightness", 0.0)

        reasons: list[str] = []
        if face_ratio < self.p("min_face_ratio", 0.18):
            reasons.append("face_too_small")
        if sharpness < self.p("min_sharpness", 25.0):
            reasons.append("image_blurry")
        if not (self.p("min_brightness", 45.0) <= brightness <= self.p("max_brightness", 225.0)):
            reasons.append("bad_lighting")
        if abs(obs.yaw) > self.p("max_yaw", 20.0) or abs(obs.pitch) > self.p("max_pitch", 20.0):
            reasons.append("face_not_frontal")

        pad = {"available": False}
        if self.p("antispoof", True):
            pad = self.services.antispoof.verdict(np.stack([crop]))
            if pad.get("available") and pad.get("passed") is False:
                reasons.append("presentation_attack_suspected")
            elif not pad.get("available") and self.p("require_antispoof_model", False):
                reasons.append("antispoof_model_missing")

        passed = not reasons
        if passed:
            session.state["face_signature"] = face_signature.signature(obs.landmarks, crop)
            self.services.artifacts.save_bytes(
                session.id, f"{self.id}_face.jpg", cv2.imencode(".jpg", crop)[1].tobytes())

        score = float(np.clip(pad.get("live_score") or 0.0, 0, 1)) if pad.get("available") else \
            float(passed)
        return StepResult(passed, score, reasons, {
            "face_ratio": round(face_ratio, 4), "sharpness": round(sharpness, 1),
            "brightness": round(brightness, 1), "yaw": round(obs.yaw, 1),
            "pitch": round(obs.pitch, 1), "antispoof": pad,
        })
