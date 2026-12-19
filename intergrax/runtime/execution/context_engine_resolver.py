# © Artur Czarnecki. All rights reserved.

"""Resolve custom ContextEngine classes from dotted refs (CE-ENG-REF) — EE owner zone."""

from __future__ import annotations

import importlib

from intergrax.context.protocols import ContextEngine
from intergrax.context.registry import ContextPluginRegistry
from intergrax.utils import attribute_access


class ContextEngineImportError(ImportError):
    """Raised when ``engine_ref`` cannot be resolved."""


class ContextEngineRefNotPermittedError(Exception):
    """``engine_ref`` is not permitted by host composition (not an ``ImportError`` on purpose)."""


def load_context_engine(
    engine_ref: str,
    *,
    registry: ContextPluginRegistry,
) -> ContextEngine:
    """Instantiate a ``ContextEngine`` from ``package.module.Class``.

    The reference must be well-formed and exactly permitted on ``registry`` (trusted plugin
    registration) before any import happens; otherwise it is refused without importing.
    """
    parts = engine_ref.split(".")
    if len(parts) < 2 or not all(part.isidentifier() for part in parts):
        raise ValueError(f"Invalid engine_ref: {engine_ref!r}")
    if not registry.is_engine_ref_permitted(engine_ref):
        raise ContextEngineRefNotPermittedError(
            f"engine_ref {engine_ref!r} is not permitted by host composition",
        )
    module_path, _, class_name = engine_ref.rpartition(".")

    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise ContextEngineImportError(
            f"Cannot import module {module_path!r} for engine_ref {engine_ref!r}",
        ) from exc

    try:
        engine_cls = attribute_access.optional(module, class_name)
    except AttributeError as exc:
        raise ContextEngineImportError(
            f"Module {module_path!r} has no attribute {class_name!r}",
        ) from exc

    if not isinstance(engine_cls, type):
        raise ContextEngineImportError(f"engine_ref {engine_ref!r} is not a class")

    instance = engine_cls(registry=registry)
    if not isinstance(instance, ContextEngine):
        raise ContextEngineImportError(
            f"engine_ref {engine_ref!r} must resolve to ContextEngine implementation",
        )
    return instance


__all__ = ["ContextEngineImportError", "ContextEngineRefNotPermittedError", "load_context_engine"]
