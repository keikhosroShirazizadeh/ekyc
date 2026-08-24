"""Step 2 - active liveness: turn your head to the requested sides.

Defeats printed photos and still images, and combined with the PAD model, most
screen replays. The required order is drawn per session, so a clip recorded for
an earlier attempt will not match.
"""
from __future__ import annotations

import random
import time

import numpy as np

from ...ml.face import FaceAnalyzer
from ...services import face_signature
from ...services.video import cut_detection, probe, sample_frames
from ..base import Step, StepResult, Submission
from ..registry import step

LABELS = {"left": "چپ", "right": "راست", "center": "روبه‌رو"}


@step("head_turn")
class HeadTurnStep(Step):
    title = "زنده‌بودن - چرخش سر"
    description = "سر خود را طبق ترتیب نمایش‌داده‌شده به چپ و راست بچرخانید."
    accepts = "multipart"

    def prepare(self, session) -> None:
        moves = list(self.p("moves", ["left", "right"]))
        if self.p("shuffle", True):
            random.SystemRandom().shuffle(moves)
        session.state[self.id] = {"sequence": moves, "issued_at": time.time(),
                                  "nonce": random.SystemRandom().randbytes(8).hex()}

    def manifest(self, session) -> dict:
        st = session.state.get(self.id, {})
        seq = st.get("sequence", ["left", "right"])
        return {
            "capture": "video",
            "sequence": seq,
            "sequence_fa": [LABELS.get(m, m) for m in seq],
            "nonce": st.get("nonce"),
            "yaw_threshold": self.p("yaw_threshold", 18.0),
            "min_duration": self.p("min_duration", 2.0),
            "max_duration": self.p("max_duration", 12.0),
            "mirror_preview": True,
        }

    def run(self, session, submission: Submission) -> StepResult:
        st = session.state.get(self.id)
        if not st:
            return StepResult(False, 0.0, ["challenge_not_issued"])
        path = submission.file("video", "file")
        if path is None:
            return StepResult(False, 0.0, ["missing_video"])

        info = probe(path)
        duration = info.get("duration", 0.0)
        reasons: list[str] = []
        if not info.get("has_video"):
            return StepResult(False, 0.0, ["no_video_stream"], {"probe": info})
        if duration and not (self.p("min_duration", 2.0) <= duration <= self.p("max_duration", 12.0)):
            reasons.append("bad_duration")
        if time.time() - st["issued_at"] > self.p("challenge_ttl", 180):
            reasons.append("challenge_expired")

        frames = sample_frames(path, max_frames=self.p("max_frames", 45))
        if len(frames) < 8:
            return StepResult(False, 0.0, ["too_few_frames"], {"frames": len(frames)})

        yaws, crops, found, sig = [], [], 0, None
        pad_max_yaw = self.p("pad_max_yaw", 25.0)   # PAD is trained on near-frontal faces
        invert = -1.0 if self.p("invert_yaw", False) else 1.0
        with FaceAnalyzer() as fa:
            for f in frames:
                obs = fa.analyze(f.image)
                if not obs.found:
                    yaws.append(np.nan)
                    continue
                found += 1
                yaws.append(invert * obs.yaw)
                crop = fa.face_crop(f.image, obs)
                if abs(obs.yaw) <= pad_max_yaw:
                    crops.append(crop)
                if sig is None and abs(obs.yaw) < 15:
                    sig = face_signature.signature(obs.landmarks, crop)

        yaw_arr = np.array(yaws, dtype=np.float32)
        coverage = found / len(frames)
        if coverage < self.p("min_face_coverage", 0.75):
            reasons.append("face_lost_during_capture")

        thr = self.p("yaw_threshold", 18.0)
        order_ok, hit_order = self._sequence_ok(yaw_arr, st["sequence"], thr)
        if not order_ok:
            reasons.append("head_movement_not_matching_challenge")

        valid = yaw_arr[~np.isnan(yaw_arr)]
        yaw_range = float(valid.max() - valid.min()) if valid.size else 0.0
        if yaw_range < self.p("min_yaw_range", 2 * thr * 0.8):
            reasons.append("insufficient_head_motion")

        jumps = np.abs(np.diff(valid)) if valid.size > 1 else np.array([0.0])
        if float(jumps.max()) > self.p("max_yaw_jump", 45.0):
            reasons.append("discontinuous_motion")
        cuts = cut_detection(frames)
        if cuts["cuts"] > self.p("max_cuts", 1):
            reasons.append("possible_video_splice")

        pad = {"available": False}
        if self.p("antispoof", True) and crops:
            pad = self.services.antispoof.verdict(
                np.stack(crops[: self.p("pad_frames", 24)]), self.p("pad_quantile", 0.5))
            if pad.get("passed") is False:
                reasons.append("presentation_attack_suspected")

        match = None
        ref = session.state.get("face_signature")
        if ref and sig:
            match = face_signature.similarity(ref, sig)
            if match < self.p("min_face_match", 0.90):
                reasons.append("face_mismatch_with_selfie")

        passed = not reasons
        score = float(np.clip(pad.get("live_score") or float(passed), 0, 1))
        return StepResult(passed, score, reasons, {
            "sequence": st["sequence"], "detected_order": hit_order,
            "yaw_min": round(float(valid.min()) if valid.size else 0.0, 1),
            "yaw_max": round(float(valid.max()) if valid.size else 0.0, 1),
            "yaw_range": round(yaw_range, 1), "coverage": round(coverage, 2),
            "duration": round(duration, 2), "cuts": cuts, "antispoof": pad,
            "pad_frames_used": len(crops),
            "face_match": None if match is None else round(match, 4),
        })

    @staticmethod
    def _sequence_ok(yaws: np.ndarray, sequence: list[str], thr: float):
        """The user must pass through center, then hit each side in order."""
        state, order = "center", []
        for y in yaws:
            if np.isnan(y):
                continue
            side = "left" if y >= thr else "right" if y <= -thr else "center"
            if side != state:
                if side != "center":
                    order.append(side)
                state = side
        # collapse repeats: left,left,right -> left,right
        collapsed = [s for i, s in enumerate(order) if i == 0 or s != order[i - 1]]
        i = 0
        for s in collapsed:
            if i < len(sequence) and s == sequence[i]:
                i += 1
        return i == len(sequence), collapsed
