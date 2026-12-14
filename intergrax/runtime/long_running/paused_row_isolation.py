"""Per-row isolation for ``list_paused``: one unreadable checkpoint row must not hide the readable ones."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

from intergrax.runtime.long_running.models import TaskCheckpoint

__all__ = ["UNREADABLE_PAUSED_CHECKPOINT_LOG_CODE", "read_paused_checkpoints"]

UNREADABLE_PAUSED_CHECKPOINT_LOG_CODE = "paused_checkpoint_unreadable"

_ROW_READ_ERRORS = (ValueError, TypeError, KeyError)


def _identity(row: Any, key: str) -> str:
    try:
        return str(row[key])
    except Exception:
        return "<unknown>"


def read_paused_checkpoints(
    rows: Iterable[Any],
    convert: Callable[[Any], TaskCheckpoint],
    log: logging.Logger,
) -> list[TaskCheckpoint]:
    """Convert rows one by one; an unreadable row is logged by identity only (no payload) and skipped.

    The row stays in the store untouched, so it is neither marked processed nor lost: it is reported again on
    every pass until an operator repairs it.
    """
    checkpoints: list[TaskCheckpoint] = []
    for row in rows:
        try:
            checkpoints.append(convert(row))
        except _ROW_READ_ERRORS as exc:
            # Only the exception class is logged: validation messages may echo the stored payload.
            log.error(
                "%s checkpoint_id=%s task_id=%s tenant_id=%s error=%s; row skipped, others processed",
                UNREADABLE_PAUSED_CHECKPOINT_LOG_CODE,
                _identity(row, "checkpoint_id"),
                _identity(row, "task_id"),
                _identity(row, "tenant_id"),
                type(exc).__name__,
            )
    return checkpoints
