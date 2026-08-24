"""The extension point of the whole system.

A verification step is one class. Implement `run()`, declare a `type` that the
frontend knows how to render, register it, and list it in config/pipeline.yaml.
Nothing else in the codebase needs to change.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..storage import Session


@dataclass
class Submission:
    """What the user sent for this step."""
    fields: dict[str, Any] = field(default_factory=dict)
    files: dict[str, Path] = field(default_factory=dict)

    def file(self, *names: str) -> Path | None:
        for n in names:
            if n in self.files:
                return self.files[n]
        return next(iter(self.files.values()), None)


@dataclass
class StepResult:
    passed: bool
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)     # machine-readable codes
    details: dict[str, Any] = field(default_factory=dict)
    fatal: bool = False                                  # if True, no retry allowed


class Step(ABC):
    """Base class for every verification stage."""

    type: str = "generic"          # matches a React component in frontend/src/steps
    title: str = ""
    description: str = ""
    accepts: str = "json"          # "json" | "multipart"
    auto: bool = False             # runs server-side, needs no user submission

    def __init__(self, id: str, params: dict | None = None, *, required: bool = True,
                 max_attempts: int = 3, title: str | None = None,
                 description: str | None = None, services: Any = None):
        self.id = id
        self.params = params or {}
        self.required = required
        self.max_attempts = max_attempts
        self.services = services
        if title:
            self.title = title
        if description:
            self.description = description

    # -- lifecycle ---------------------------------------------------------
    def prepare(self, session: Session) -> None:
        """Called when the step becomes current. Generate challenges here."""

    def manifest(self, session: Session) -> dict:
        """Extra data the UI needs (challenge text, thresholds, hints)."""
        return {}

    @abstractmethod
    def run(self, session: Session, submission: Submission) -> StepResult:
        ...

    # -- helpers -----------------------------------------------------------
    def p(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def describe(self, session: Session | None = None) -> dict:
        return {
            "id": self.id, "type": self.type, "title": self.title,
            "description": self.description, "accepts": self.accepts,
            "required": self.required, "max_attempts": self.max_attempts,
            "auto": self.auto,
            "params": self.manifest(session) if session is not None else {},
        }
