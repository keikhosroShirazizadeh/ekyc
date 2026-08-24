"""Configuration: environment variables + config/pipeline.yaml. No hidden defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BASE_DIR.parent


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _bool(key: str, default: bool) -> bool:
    return _env(key, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    app_name: str = "eKYC Platform"
    pipeline_file: Path = field(default_factory=lambda: Path(
        _env("EKYC_PIPELINE", str(BASE_DIR / "config" / "pipeline.yaml"))))
    storage_dir: Path = field(default_factory=lambda: Path(
        _env("EKYC_STORAGE", str(BASE_DIR / "storage"))))
    weights_dir: Path = field(default_factory=lambda: Path(
        _env("EKYC_WEIGHTS", str(BASE_DIR / "app" / "ml" / "weights"))))
    session_ttl_seconds: int = int(_env("EKYC_SESSION_TTL", "1800"))
    cors_origins: list[str] = field(default_factory=lambda: [
        o for o in _env("EKYC_CORS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o])
    keep_media: bool = _bool("EKYC_KEEP_MEDIA", True)

    # --- external identity provider -------------------------------------
    identity_provider: str = _env("EKYC_IDENTITY_PROVIDER", "mock")      # mock | http
    identity_url: str = _env("EKYC_IDENTITY_URL", "")
    identity_method: str = _env("EKYC_IDENTITY_METHOD", "POST")
    identity_auth_header: str = _env("EKYC_IDENTITY_AUTH_HEADER", "Authorization")
    identity_token: str = _env("EKYC_IDENTITY_TOKEN", "")
    identity_timeout: float = float(_env("EKYC_IDENTITY_TIMEOUT", "12"))
    identity_match_path: str = _env("EKYC_IDENTITY_MATCH_PATH", "result.matched")
    identity_message_path: str = _env("EKYC_IDENTITY_MESSAGE_PATH", "result.message")

    # --- success / completion hook --------------------------------------
    completion_url: str = _env("EKYC_COMPLETION_URL", "")
    completion_token: str = _env("EKYC_COMPLETION_TOKEN", "")
    completion_secret: str = _env("EKYC_COMPLETION_SECRET", "change-me")
    completion_timeout: float = float(_env("EKYC_COMPLETION_TIMEOUT", "12"))

    # --- optional speech-to-text ----------------------------------------
    asr_url: str = _env("EKYC_ASR_URL", "")
    asr_token: str = _env("EKYC_ASR_TOKEN", "")

    def pipeline_spec(self) -> list[dict]:
        data = yaml.safe_load(self.pipeline_file.read_text("utf-8"))
        steps = data.get("pipeline", data if isinstance(data, list) else [])
        if not steps:
            raise ValueError(f"no steps defined in {self.pipeline_file}")
        return steps


settings = Settings()
