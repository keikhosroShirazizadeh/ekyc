"""Session state and artifact storage.

`InMemorySessionStore` is the default. Anything implementing `SessionStore`
(Redis, Postgres, ...) can be dropped in without touching the pipeline.
"""
from __future__ import annotations

import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol


@dataclass
class StepRecord:
    step_id: str
    passed: bool
    score: float = 0.0
    attempts: int = 0
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    completed_at: float | None = None


@dataclass
class Session:
    id: str
    created_at: float
    updated_at: float
    status: str = "in_progress"          # in_progress | passed | failed | expired
    cursor: int = 0                      # index into the pipeline
    records: dict[str, StepRecord] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)   # challenges, signatures, ...
    identity: dict[str, Any] = field(default_factory=dict)
    reference: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_public(self) -> dict:
        d = asdict(self)
        d["records"] = {k: asdict(v) for k, v in self.records.items()}
        d.pop("state", None)                              # server-only (holds challenges)
        return d


class SessionStore(Protocol):
    def create(self, metadata: dict | None = None) -> Session: ...
    def get(self, session_id: str) -> Session | None: ...
    def save(self, session: Session) -> None: ...
    def delete(self, session_id: str) -> None: ...
    def all(self) -> Iterable[Session]: ...


class InMemorySessionStore:
    def __init__(self, ttl: int = 1800):
        self._d: dict[str, Session] = {}
        self._lock = threading.RLock()
        self.ttl = ttl

    def create(self, metadata: dict | None = None) -> Session:
        now = time.time()
        s = Session(id=uuid.uuid4().hex, created_at=now, updated_at=now,
                    metadata=metadata or {})
        with self._lock:
            self._d[s.id] = s
        return s

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            s = self._d.get(session_id)
        if s and time.time() - s.created_at > self.ttl and s.status == "in_progress":
            s.status = "expired"
        return s

    def save(self, session: Session) -> None:
        session.updated_at = time.time()
        with self._lock:
            self._d[session.id] = session

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._d.pop(session_id, None)

    def all(self):
        with self._lock:
            return list(self._d.values())

    def purge_expired(self) -> int:
        cutoff = time.time() - self.ttl
        with self._lock:
            dead = [k for k, v in self._d.items() if v.created_at < cutoff]
            for k in dead:
                self._d.pop(k, None)
        return len(dead)


class ArtifactStore:
    """Media captured during a session, on local disk by default."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def dir_for(self, session_id: str) -> Path:
        d = self.root / session_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_bytes(self, session_id: str, name: str, data: bytes) -> Path:
        p = self.dir_for(session_id) / name
        p.write_bytes(data)
        return p

    def purge(self, session_id: str) -> None:
        shutil.rmtree(self.root / session_id, ignore_errors=True)
