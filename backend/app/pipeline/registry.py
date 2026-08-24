"""Type name -> Step class. Import a module and its steps become available."""
from __future__ import annotations

import importlib
import pkgutil
from typing import Type

from .base import Step

_REGISTRY: dict[str, Type[Step]] = {}


def step(type_name: str):
    def deco(cls: Type[Step]) -> Type[Step]:
        cls.type = type_name
        if type_name in _REGISTRY and _REGISTRY[type_name] is not cls:
            raise ValueError(f"step type '{type_name}' already registered")
        _REGISTRY[type_name] = cls
        return cls
    return deco


def get(type_name: str) -> Type[Step]:
    if type_name not in _REGISTRY:
        raise KeyError(f"unknown step type '{type_name}'. known: {sorted(_REGISTRY)}")
    return _REGISTRY[type_name]


def known() -> list[str]:
    return sorted(_REGISTRY)


def autodiscover(package: str = "app.pipeline.steps") -> None:
    """Import every module under app/pipeline/steps so decorators run."""
    mod = importlib.import_module(package)
    for info in pkgutil.iter_modules(mod.__path__):
        importlib.import_module(f"{package}.{info.name}")
