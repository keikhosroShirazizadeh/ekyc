"""Example of adding a stage: national-card capture with an optional OCR hook.

Disabled in config/pipeline.yaml. Enable it (and drop a matching React component
in frontend/src/steps) to see how a new stage slots into the flow.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..base import Step, StepResult, Submission
from ..registry import step


@step("document_capture")
class DocumentCaptureStep(Step):
    title = "تصویر کارت ملی"
    description = "کارت ملی خود را داخل کادر قرار دهید و عکس بگیرید."
    accepts = "multipart"

    def manifest(self, session) -> dict:
        return {"capture": "image", "aspect_ratio": self.p("aspect_ratio", 1.585),
                "side": self.p("side", "front")}

    def run(self, session, submission: Submission) -> StepResult:
        path = submission.file("image", "file", "document")
        if path is None:
            return StepResult(False, 0.0, ["missing_image"])
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return StepResult(False, 0.0, ["unreadable_image"])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        glare = float((gray > 250).mean())
        reasons = []
        if sharpness < self.p("min_sharpness", 60):
            reasons.append("image_blurry")
        if glare > self.p("max_glare", 0.05):
            reasons.append("glare_detected")
        if min(img.shape[:2]) < self.p("min_side_px", 480):
            reasons.append("resolution_too_low")
        return StepResult(not reasons, float(not reasons), reasons,
                          {"sharpness": round(sharpness, 1), "glare": round(glare, 4),
                           "size": list(img.shape[:2])})
