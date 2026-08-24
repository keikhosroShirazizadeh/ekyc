"""Step 4 - spoken challenge with audio/visual sync verification.

Layered defence, because no single signal settles 'is this happening live?':

  1. Freshness  - the sentence (with a random spelled-out number) is drawn on the
                  server the moment the step opens, and the clip must arrive
                  inside a short TTL. A pre-recorded answer cannot contain a
                  number it never heard.
  2. A/V sync   - SyncLite scores lip motion against the waveform. Replays through
                  a second screen, re-dubbed audio and lip-sync generators drift
                  off the zero offset or flatten the confidence curve.
  3. PAD        - the anti-spoofing CNN runs on sampled face crops.
  4. Replay     - exact and perceptual hashes reject media reused across sessions.
  5. Continuity - face must match the selfie, mouth must actually move, and the
                  clip must not contain splices.
  6. ASR        - optional: transcript must contain the challenge keywords.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from ...services import face_signature
from ...services.asr import keyword_recall
from ...services.replay_guard import phash, sha256_file
from ...services.sentence_bank import draw_challenge
from ...ml.face import FaceAnalyzer
from ...services.video import cut_detection, probe, sample_frames
from ..base import Step, StepResult, Submission
from ..registry import step


@step("speech_challenge")
class SpeechChallengeStep(Step):
    title = "جمله چالشی"
    description = "جمله نمایش‌داده‌شده را با صدای رسا مقابل دوربین بخوانید."
    accepts = "multipart"

    def prepare(self, session) -> None:
        challenge = draw_challenge(session.identity.get("full_name"))
        challenge["issued_at"] = time.time()
        session.state[self.id] = challenge

    def manifest(self, session) -> dict:
        c = session.state.get(self.id, {})
        return {
            "capture": "video_audio",
            "sentence": c.get("text", ""),
            "nonce": c.get("nonce"),
            "issued_at": c.get("issued_at"),
            "ttl": self.p("challenge_ttl", 120),
            "min_duration": self.p("min_duration", 2.5),
            "max_duration": self.p("max_duration", 15.0),
        }

    def run(self, session, submission: Submission) -> StepResult:
        c = session.state.get(self.id)
        if not c:
            return StepResult(False, 0.0, ["challenge_not_issued"])
        path = submission.file("video", "file")
        if path is None:
            return StepResult(False, 0.0, ["missing_video"])

        reasons: list[str] = []
        details: dict = {"challenge": {"text": c["text"], "nonce": c["nonce"]}}

        # 1 --- freshness ---------------------------------------------------
        elapsed = time.time() - c["issued_at"]
        details["elapsed_since_challenge"] = round(elapsed, 2)
        if elapsed > self.p("challenge_ttl", 120):
            reasons.append("challenge_expired")

        info = probe(path)
        duration = info.get("duration", 0.0)
        details["duration"] = round(duration, 2)
        details["has_audio"] = info.get("has_audio")
        if not info.get("has_audio"):
            reasons.append("no_audio_stream")
        if not info.get("has_video"):
            reasons.append("no_video_stream")
        if duration and not (self.p("min_duration", 2.5) <= duration <= self.p("max_duration", 15.0)):
            reasons.append("bad_duration")
        if duration and duration > elapsed + 1.5:
            # the clip is longer than the time the challenge has existed
            reasons.append("recorded_before_challenge")

        # 2 --- A/V sync ----------------------------------------------------
        sync, stats = self.services.avsync.score_video(path, with_stats=True)
        details["av_sync"] = {k: v for k, v in sync.items() if k != "curve"}
        details["av_sync_curve"] = sync.get("curve")
        if not sync.get("available"):
            if self.p("require_avsync_model", False):
                reasons.append("avsync_model_missing")
        elif not sync.get("passed"):
            reasons.append("audio_video_out_of_sync")

        # 3/5 --- face continuity, mouth motion, PAD -------------------------
        found = [s for s in stats if s["found"]]
        coverage = len(found) / max(len(stats), 1)
        details["face_coverage"] = round(coverage, 2)
        if coverage < self.p("min_face_coverage", 0.7):
            reasons.append("face_lost_during_capture")

        mouth = np.array([s["mouth_open"] for s in found], dtype=np.float32)
        motion = float(mouth.std()) if mouth.size else 0.0
        details["mouth_motion"] = round(motion, 4)
        if motion < self.p("min_mouth_motion", 0.006):
            reasons.append("mouth_not_moving")

        crops = [s["face"] for s in found if s["face"] is not None]
        pad = {"available": False}
        if self.p("antispoof", True) and crops:
            pad = self.services.antispoof.verdict(
                np.stack(crops[: self.p("pad_frames", 24)]), self.p("pad_quantile", 0.45))
            if pad.get("passed") is False:
                reasons.append("presentation_attack_suspected")
        details["antispoof"] = pad

        # face continuity against the selfie, on a few well-posed frames
        match = None
        ref = session.state.get("face_signature")
        sampled = sample_frames(path, max_frames=self.p("probe_frames", 12))
        if ref:
            with FaceAnalyzer() as fa:
                for fr in sampled:
                    obs = fa.analyze(fr.image)
                    if obs.found and abs(obs.yaw) < 25:
                        match = face_signature.similarity(
                            ref, face_signature.signature(obs.landmarks,
                                                          fa.face_crop(fr.image, obs)))
                        break
            details["face_match"] = None if match is None else round(match, 4)
            if match is not None and match < self.p("min_face_match", 0.90):
                reasons.append("face_mismatch_with_selfie")

        # 4 --- replay --------------------------------------------------------
        if self.p("replay_guard", True):
            hashes = [phash(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY))
                      for f in sampled[:3]]
            dup = self.services.replay.check_and_register(sha256_file(path), hashes,
                                                          session.id)
            details["replay"] = dup
            if dup.get("duplicate"):
                reasons.append("media_reused")

        cuts = cut_detection(sampled)
        details["cuts"] = cuts
        if cuts["cuts"] > self.p("max_cuts", 1):
            reasons.append("possible_video_splice")

        # 6 --- optional transcript -----------------------------------------
        details["transcript_checked"] = False
        if self.p("check_transcript", True) and self.services.transcriber.available:
            tr = self.services.transcriber.transcribe(path)
            recall = keyword_recall(tr.get("text", ""), c.get("keywords", []))
            details.update({"transcript_checked": True, "transcript": tr.get("text", ""),
                            "keyword_recall": round(recall, 2)})
            if recall < self.p("min_keyword_recall", 0.6):
                reasons.append("spoken_sentence_mismatch")

        passed = not reasons
        score = float(np.mean([
            sync.get("sync_probability", 0.0) if sync.get("available") else float(passed),
            pad.get("live_score") if pad.get("available") and pad.get("live_score") is not None
            else float(passed),
        ]))
        return StepResult(passed, round(score, 4), reasons, details)
