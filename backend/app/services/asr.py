"""Optional speech-to-text check for the spoken challenge.

Nothing ships with an offline Persian ASR model, so this is a thin adapter: set
EKYC_ASR_URL to any service that accepts multipart audio and returns
{"text": "..."}. When it is not configured the step falls back to A/V sync plus
challenge freshness, and reports `transcript_checked: false` honestly.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import httpx

log = logging.getLogger(__name__)
_NORM = str.maketrans({"ي": "ی", "ك": "ک", "‌": " ", "ۀ": "ه", "أ": "ا", "إ": "ا", "آ": "ا"})


def normalize_fa(text: str) -> str:
    t = (text or "").translate(_NORM)
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def keyword_recall(transcript: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    t = normalize_fa(transcript)
    hit = sum(1 for k in keywords if normalize_fa(k) and normalize_fa(k) in t)
    return hit / len(keywords)


class Transcriber:
    def __init__(self, url: str = "", token: str = "", timeout: float = 30.0):
        self.url, self.token, self.timeout = url, token, timeout

    @property
    def available(self) -> bool:
        return bool(self.url)

    def transcribe(self, audio_path: str | Path, language: str = "fa") -> dict:
        if not self.available:
            return {"available": False, "text": ""}
        try:
            with open(audio_path, "rb") as f:
                headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
                with httpx.Client(timeout=self.timeout) as c:
                    r = c.post(self.url, files={"file": (Path(audio_path).name, f)},
                               data={"language": language}, headers=headers)
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            return {"available": True, "ok": r.is_success,
                    "text": str(body.get("text", "")), "raw": body}
        except Exception as exc:                                   # noqa: BLE001
            log.warning("ASR call failed: %s", exc)
            return {"available": True, "ok": False, "text": "", "error": str(exc)}
