"""Builds the pipeline from YAML and drives a session through it."""
from __future__ import annotations

import time
from typing import Any

from ..storage import Session, StepRecord
from . import registry
from .base import Step, StepResult, Submission


class Pipeline:
    def __init__(self, spec: list[dict], services: Any = None):
        registry.autodiscover()
        self.steps: list[Step] = []
        seen = set()
        for entry in spec:
            if not entry.get("enabled", True):
                continue
            sid = entry.get("id") or entry["type"]
            if sid in seen:
                raise ValueError(f"duplicate step id '{sid}'")
            seen.add(sid)
            cls = registry.get(entry["type"])
            self.steps.append(cls(
                id=sid, params=entry.get("params", {}),
                required=entry.get("required", True),
                max_attempts=entry.get("max_attempts", 3),
                title=entry.get("title"), description=entry.get("description"),
                services=services,
            ))
        self.services = services

    # ------------------------------------------------------------------ view
    def describe(self, session: Session | None = None) -> list[dict]:
        return [s.describe(session) for s in self.steps]

    def by_id(self, step_id: str) -> Step | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def current(self, session: Session) -> Step | None:
        if session.cursor >= len(self.steps):
            return None
        return self.steps[session.cursor]

    def progress(self, session: Session) -> dict:
        cur = self.current(session)
        return {
            "session": session.to_public(),
            "total_steps": len(self.steps),
            "completed_steps": sum(1 for r in session.records.values() if r.passed),
            "current_step": cur.describe(session) if cur else None,
            "steps": [{"id": s.id, "type": s.type, "title": s.title,
                       "required": s.required,
                       "status": self._status(session, s)} for s in self.steps],
        }

    @staticmethod
    def _status(session: Session, s: Step) -> str:
        rec = session.records.get(s.id)
        if rec is None:
            return "pending"
        return "passed" if rec.passed else "failed"

    # ----------------------------------------------------------------- drive
    def begin(self, session: Session) -> dict:
        """Prepare the current step (and auto-run any server-only steps)."""
        while True:
            cur = self.current(session)
            if cur is None:
                self._finish(session)
                break
            if not cur.auto:
                cur.prepare(session)
                break
            self.submit(session, cur.id, Submission())
            if session.status != "in_progress":
                break
        return self.progress(session)

    def submit(self, session: Session, step_id: str, submission: Submission) -> dict:
        if session.status != "in_progress":
            raise PermissionError(f"session is {session.status}")
        cur = self.current(session)
        if cur is None:
            raise PermissionError("pipeline already complete")
        if step_id != cur.id:
            raise PermissionError(f"expected step '{cur.id}', got '{step_id}'")

        rec = session.records.get(cur.id) or StepRecord(step_id=cur.id, passed=False)
        rec.attempts += 1
        try:
            result = cur.run(session, submission)
        except Exception as exc:                                  # noqa: BLE001
            result = StepResult(False, 0.0, [f"internal_error:{type(exc).__name__}"],
                                {"error": str(exc)})
        rec.passed = result.passed
        rec.score = result.score
        rec.reasons = result.reasons
        rec.details = result.details
        rec.completed_at = time.time() if result.passed else None
        session.records[cur.id] = rec

        if result.passed:
            session.cursor += 1
            nxt = self.current(session)
            if nxt is not None and not nxt.auto:
                nxt.prepare(session)
            elif nxt is not None and nxt.auto:
                return self.begin(session)
            else:
                self._finish(session)
        elif result.fatal or (rec.attempts >= cur.max_attempts and cur.required):
            session.status = "failed"
        elif rec.attempts >= cur.max_attempts and not cur.required:
            session.cursor += 1
            return self.begin(session)
        return self.progress(session)

    def retry(self, session: Session, step_id: str) -> dict:
        """Re-issue a fresh challenge for the current step."""
        cur = self.current(session)
        if cur is None or cur.id != step_id:
            raise PermissionError("step is not active")
        cur.prepare(session)
        return self.progress(session)

    def _finish(self, session: Session) -> None:
        required_ok = all(r.passed for sid, r in session.records.items()
                          if (st := self.by_id(sid)) and st.required)
        covered = all(s.id in session.records for s in self.steps if s.required)
        session.status = "passed" if (required_ok and covered) else "failed"
