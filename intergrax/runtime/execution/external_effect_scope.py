# © Artur Czarnecki. All rights reserved.

"""Execution-owned record of the external effects a shadow execution attempted (AHS-W6-03).

While a recorder is bound, the canonical tool boundary (``RuntimeToolInvoker``) refuses every
tool with side effects before it runs and records the attempt here. The binding is a context
variable, so it follows the execution through its tasks and copied thread contexts.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class ExternalEffectRecorder:
    """Attempted external effects of one bound execution; safe to record from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._attempts: list[str] = []

    def record_refused(self, tool_id: str) -> None:
        with self._lock:
            self._attempts.append(tool_id)

    @property
    def refused_tool_ids(self) -> tuple[str, ...]:
        """One entry per refused attempt."""
        with self._lock:
            return tuple(self._attempts)


_ACTIVE: ContextVar[ExternalEffectRecorder | None] = ContextVar("igx_external_effect_recorder", default=None)


def active_external_effect_recorder() -> ExternalEffectRecorder | None:
    return _ACTIVE.get()


@contextmanager
def refuse_external_effects() -> Iterator[ExternalEffectRecorder]:
    """Refuse and record every external effect attempted inside the block."""
    recorder = ExternalEffectRecorder()
    token = _ACTIVE.set(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE.reset(token)


__all__ = ["ExternalEffectRecorder", "active_external_effect_recorder", "refuse_external_effects"]
