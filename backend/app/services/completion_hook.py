"""Fires the downstream 'verification succeeded' call, HMAC-signed."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
import uuid

import httpx

log = logging.getLogger(__name__)


def sign(secret: str, body: bytes, timestamp: str) -> str:
    return hmac.new(secret.encode(), f"{timestamp}.".encode() + body,
                    hashlib.sha256).hexdigest()


class CompletionHook:
    def __init__(self, url: str = "", token: str = "", secret: str = "",
                 timeout: float = 12.0):
        self.url, self.token, self.secret, self.timeout = url, token, secret, timeout

    def fire(self, payload: dict) -> dict:
        reference = payload.get("reference") or uuid.uuid4().hex[:12].upper()
        payload = {**payload, "reference": reference,
                   "issued_at": int(time.time())}
        if not self.url:
            log.info("completion hook not configured; skipping call")
            return {"called": False, "reference": reference,
                    "note": "EKYC_COMPLETION_URL is not set"}
        body = json.dumps(payload, ensure_ascii=False).encode()
        ts = str(int(time.time()))
        headers = {"Content-Type": "application/json", "X-Ekyc-Timestamp": ts,
                   "X-Ekyc-Signature": sign(self.secret, body, ts)}
        if self.token:
            headers["Authorization"] = (self.token if " " in self.token
                                        else f"Bearer {self.token}")
        try:
            with httpx.Client(timeout=self.timeout) as c:
                r = c.post(self.url, content=body, headers=headers)
            ok = r.is_success
            try:
                data = r.json()
            except Exception:                                  # noqa: BLE001
                data = {"text": r.text[:1000]}
            return {"called": True, "ok": ok, "status": r.status_code,
                    "reference": reference, "response": data}
        except httpx.HTTPError as exc:
            log.error("completion hook failed: %s", exc)
            return {"called": True, "ok": False, "reference": reference,
                    "error": str(exc)}
