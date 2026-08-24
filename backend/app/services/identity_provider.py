"""Calls the external identity-verification service (Shahkar / Sabt-e Ahval / any REST API).

Swap providers with EKYC_IDENTITY_PROVIDER=mock|http, or register your own:

    from app.services.identity_provider import register_provider
    register_provider("my_bank", MyProvider)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import httpx

log = logging.getLogger(__name__)


@dataclass
class IdentityQuery:
    national_id: str
    first_name: str
    last_name: str
    birth_date: str
    calendar: str = "jalali"
    extra: dict[str, Any] | None = None

    def as_payload(self) -> dict:
        return {"nationalCode": self.national_id, "firstName": self.first_name,
                "lastName": self.last_name, "birthDate": self.birth_date,
                "calendar": self.calendar, **(self.extra or {})}


@dataclass
class IdentityResult:
    matched: bool
    message: str = ""
    raw: dict[str, Any] | None = None
    status_code: int | None = None
    error: str | None = None


class IdentityProvider(Protocol):
    def verify(self, q: IdentityQuery) -> IdentityResult: ...


def dig(data: Any, path: str, default: Any = None) -> Any:
    """Read 'result.matched' or 'data.0.status' out of a decoded JSON body."""
    cur = data
    for part in (path or "").split("."):
        if part == "":
            continue
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
                continue
            except (ValueError, IndexError):
                return default
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def _truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v == 1
    if isinstance(v, str):
        return v.strip().lower() in {"true", "1", "yes", "ok", "matched", "valid",
                                     "success", "تایید", "تأیید"}
    return False


class MockIdentityProvider:
    """Offline stand-in used for development and tests.

    Accepts any structurally valid record whose national code does not start with
    a 0 marker used as a 'known bad' fixture (00...). Never use in production.
    """

    def verify(self, q: IdentityQuery) -> IdentityResult:
        bad = q.national_id.startswith("00")
        return IdentityResult(
            matched=not bad,
            message="mock: اطلاعات هویتی مطابقت دارد" if not bad else "mock: عدم تطابق",
            raw={"provider": "mock", "query": q.as_payload()},
        )


class HttpIdentityProvider:
    """Generic REST client. Configure the URL, auth header and the JSON paths
    that carry the match flag and the human-readable message."""

    def __init__(self, url: str, *, method: str = "POST", token: str = "",
                 auth_header: str = "Authorization", timeout: float = 12.0,
                 match_path: str = "result.matched",
                 message_path: str = "result.message",
                 payload_builder: Callable[[IdentityQuery], dict] | None = None,
                 headers: dict[str, str] | None = None):
        self.url, self.method, self.timeout = url, method.upper(), timeout
        self.match_path, self.message_path = match_path, message_path
        self.build_payload = payload_builder or (lambda q: q.as_payload())
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        if token:
            self.headers[auth_header] = token if " " in token else f"Bearer {token}"

    def verify(self, q: IdentityQuery) -> IdentityResult:
        payload = self.build_payload(q)
        try:
            with httpx.Client(timeout=self.timeout) as client:
                if self.method == "GET":
                    r = client.get(self.url, params=payload, headers=self.headers)
                else:
                    r = client.request(self.method, self.url, json=payload,
                                       headers=self.headers)
        except httpx.HTTPError as exc:
            log.warning("identity provider unreachable: %s", exc)
            return IdentityResult(False, "سرویس استعلام در دسترس نیست",
                                  error=str(exc))
        try:
            body = r.json()
        except json.JSONDecodeError:
            body = {"text": r.text[:2000]}
        matched = _truthy(dig(body, self.match_path)) and r.is_success
        return IdentityResult(matched=matched,
                              message=str(dig(body, self.message_path, "") or ""),
                              raw=body if isinstance(body, dict) else {"body": body},
                              status_code=r.status_code)


_PROVIDERS: dict[str, Callable[..., IdentityProvider]] = {}


def register_provider(name: str, factory: Callable[..., IdentityProvider]) -> None:
    _PROVIDERS[name] = factory


def build_provider(settings) -> IdentityProvider:
    name = (settings.identity_provider or "mock").lower()
    if name in _PROVIDERS:
        return _PROVIDERS[name](settings)
    if name == "http":
        if not settings.identity_url:
            raise ValueError("EKYC_IDENTITY_URL is required when provider=http")
        return HttpIdentityProvider(
            settings.identity_url, method=settings.identity_method,
            token=settings.identity_token, auth_header=settings.identity_auth_header,
            timeout=settings.identity_timeout, match_path=settings.identity_match_path,
            message_path=settings.identity_message_path)
    return MockIdentityProvider()
