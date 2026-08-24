"""Lazily-built singletons shared by every step."""
from __future__ import annotations

from functools import cached_property

from ..config import Settings, settings as default_settings
from ..storage import ArtifactStore
from .asr import Transcriber
from .completion_hook import CompletionHook
from .identity_provider import build_provider
from .replay_guard import ReplayGuard


class Services:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or default_settings
        self.artifacts = ArtifactStore(self.settings.storage_dir)
        self.replay = ReplayGuard()

    @cached_property
    def identity(self):
        return build_provider(self.settings)

    @cached_property
    def completion(self) -> CompletionHook:
        s = self.settings
        return CompletionHook(s.completion_url, s.completion_token,
                              s.completion_secret, s.completion_timeout)

    @cached_property
    def transcriber(self) -> Transcriber:
        return Transcriber(self.settings.asr_url, self.settings.asr_token)

    @cached_property
    def antispoof(self):
        from ..ml.antispoof.infer import AntiSpoofDetector
        return AntiSpoofDetector(self.settings.weights_dir / "antispoof_v1.onnx")

    @cached_property
    def avsync(self):
        from ..ml.avsync.infer import AVSyncScorer
        return AVSyncScorer(self.settings.weights_dir / "avsync_v1.onnx")

    def face_analyzer(self, static: bool = False):
        """MediaPipe graphs are not thread-safe: build one per request."""
        from ..ml.face import FaceAnalyzer
        return FaceAnalyzer(static=static)

    def model_status(self) -> dict:
        return {
            "antispoof": {"loaded": self.antispoof.available,
                          "path": str(self.antispoof.path),
                          "meta": self.antispoof.meta},
            "avsync": {"loaded": self.avsync.available,
                       "path": str(self.avsync.path), "meta": self.avsync.meta},
            "identity_provider": type(self.identity).__name__,
            "asr": self.transcriber.available,
            "completion_hook": bool(self.settings.completion_url),
        }
