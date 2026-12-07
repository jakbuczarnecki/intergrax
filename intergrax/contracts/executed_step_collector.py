# © Artur Czarnecki. All rights reserved.

"""Per-run collector of executed agent steps, read by post-run governance (EC-06)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

# Trace tags that mark a persisted event as one replay step boundary.
REPLAY_STEP_ID_TAG = "replay_step_id"
REPLAY_STEP_STATUS_TAG = "replay_step_status"


@dataclass(slots=True)
class ExecutedStep:
    """One step execution; ``status`` stays ``failed`` unless the step returned."""

    step_id: str
    started_at: float
    finished_at: float | None = None
    status: str = "failed"


_ACTIVE: ContextVar[list[ExecutedStep] | None] = ContextVar("intergrax_executed_steps", default=None)


@contextmanager
def bind_step_collector() -> Iterator[list[ExecutedStep]]:
    steps: list[ExecutedStep] = []
    token = _ACTIVE.set(steps)
    try:
        yield steps
    finally:
        _ACTIVE.reset(token)


def active_executed_steps() -> list[ExecutedStep]:
    return list(_ACTIVE.get() or ())


@contextmanager
def collect_executed_step(step_id: str) -> Iterator[None]:
    """Record one execution; every execution counts, retries of one step included."""
    steps = _ACTIVE.get()
    if steps is None:
        yield
        return
    record = ExecutedStep(step_id=f"{step_id}#{len(steps) + 1}", started_at=time.time())
    steps.append(record)
    try:
        yield
        record.status = "finished"
    finally:
        record.finished_at = time.time()
