"""HTTP surface. The frontend only ever needs these six endpoints."""
from __future__ import annotations

import json
import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from ..config import settings
from ..pipeline.base import Submission
from ..pipeline.runner import Pipeline
from ..pipeline.registry import known as known_step_types
from ..services.container import Services
from ..storage import InMemorySessionStore

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1")

services = Services(settings)
sessions = InMemorySessionStore(ttl=settings.session_ttl_seconds)
pipeline = Pipeline(settings.pipeline_spec(), services=services)

ALLOWED_MEDIA = {"image/jpeg", "image/png", "image/webp", "video/webm", "video/mp4",
                 "video/quicktime", "video/x-matroska", "application/octet-stream"}
MAX_UPLOAD_MB = 40


def _session_or_404(session_id: str):
    s = sessions.get(session_id)
    if s is None:
        raise HTTPException(404, "session not found")
    return s


@router.get("/health")
def health() -> dict:
    from ..ml.face import FaceAnalyzer
    with FaceAnalyzer(static=True) as fa:
        backend = fa.backend
    return {"status": "ok", "app": settings.app_name, "time": int(time.time()),
            "face_backend": backend, "models": services.model_status(),
            "step_types": known_step_types()}


@router.get("/pipeline")
def describe_pipeline() -> dict:
    return {"steps": pipeline.describe(), "registered_types": known_step_types()}


@router.post("/sessions")
async def create_session(request: Request) -> dict:
    try:
        body = await request.json()
    except Exception:                                          # noqa: BLE001
        body = {}
    s = sessions.create(metadata={"client": body.get("client"),
                                  "ip": request.client.host if request.client else None})
    state = pipeline.begin(s)
    sessions.save(s)
    return state


@router.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    s = _session_or_404(session_id)
    return pipeline.progress(s)


@router.post("/sessions/{session_id}/steps/{step_id}/retry")
def retry_step(session_id: str, step_id: str) -> dict:
    s = _session_or_404(session_id)
    try:
        out = pipeline.retry(s, step_id)
    except PermissionError as exc:
        raise HTTPException(409, str(exc)) from exc
    sessions.save(s)
    return out


@router.post("/sessions/{session_id}/steps/{step_id}")
async def submit_step(session_id: str, step_id: str, request: Request) -> dict:
    s = _session_or_404(session_id)
    if s.status != "in_progress":
        raise HTTPException(409, f"session is {s.status}")

    fields: dict = {}
    files: dict = {}
    ctype = request.headers.get("content-type", "")
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        for key, value in form.multi_items():
            if hasattr(value, "filename") and value.filename:
                if value.content_type and value.content_type.split(";")[0] not in ALLOWED_MEDIA:
                    raise HTTPException(415, f"unsupported media type {value.content_type}")
                data = await value.read()
                if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, "file too large")
                suffix = (value.filename.rsplit(".", 1)[-1] or "bin")[:8]
                name = f"{step_id}_{uuid.uuid4().hex[:8]}.{suffix}"
                files[key] = services.artifacts.save_bytes(s.id, name, data)
            elif key == "payload":
                try:
                    fields.update(json.loads(value))
                except json.JSONDecodeError:
                    raise HTTPException(400, "payload must be valid JSON") from None
            else:
                fields[key] = value
    else:
        try:
            fields = await request.json()
        except Exception:                                      # noqa: BLE001
            fields = {}
        if not isinstance(fields, dict):
            raise HTTPException(400, "body must be a JSON object")

    try:
        out = pipeline.submit(s, step_id, Submission(fields=fields, files=files))
    except PermissionError as exc:
        raise HTTPException(409, str(exc)) from exc
    sessions.save(s)

    if s.status != "in_progress" and not settings.keep_media:
        services.artifacts.purge(s.id)
    return out


@router.get("/sessions/{session_id}/result")
def result(session_id: str) -> JSONResponse:
    s = _session_or_404(session_id)
    payload = {
        "session_id": s.id, "status": s.status, "reference": s.reference,
        "identity": s.identity,
        "steps": {sid: {"passed": r.passed, "score": r.score, "attempts": r.attempts,
                        "reasons": r.reasons} for sid, r in s.records.items()},
    }
    return JSONResponse(payload, status_code=200 if s.status == "passed" else 202)
