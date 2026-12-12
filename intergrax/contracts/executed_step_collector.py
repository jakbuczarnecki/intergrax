# © Artur Czarnecki. All rights reserved.

"""Per-run collector of executed agent steps, read by post-run governance (EC-06)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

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


@dataclass(slots=True)
class StepCollector:
    """Steps of one invocation; ``resumed`` means earlier invocations' steps are missing."""

    resumed: bool = False
    steps: list[ExecutedStep] = field(default_factory=list)


_ACTIVE: ContextVar[StepCollector | None] = ContextVar("intergrax_executed_steps", default=None)


@contextmanager
def bind_step_collector(*, resumed: bool = False) -> Iterator[StepCollector]:
    collector = StepCollector(resumed=resumed)
    token = _ACTIVE.set(collector)
    try:
        yield collector
    finally:
        _ACTIVE.reset(token)


def active_executed_steps() -> list[ExecutedStep]:
    collector = _ACTIVE.get()
    return [] if collector is None else list(collector.steps)


def mark_run_resumed() -> None:
    collector = _ACTIVE.get()
    if collector is not None:
        collector.resumed = True


def active_run_is_resumed() -> bool:
    collector = _ACTIVE.get()
    return collector is not None and collector.resumed


@contextmanager
def collect_executed_step(step_id: str) -> Iterator[None]:
    """Record one execution; every execution counts, retries of one step included."""
    collector = _ACTIVE.get()
    if collector is None:
        yield
        return
    steps = collector.steps
    record = ExecutedStep(step_id=f"{step_id}#{len(steps) + 1}", started_at=time.time())
    steps.append(record)
    try:
        yield
        record.status = "finished"
    finally:
        record.finished_at = time.time()
