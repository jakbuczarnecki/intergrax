# © Artur Czarnecki. All rights reserved.
# Intergrax framework — proprietary and confidential.

"""Retry DTOs without agent-engine dependencies (Phase Q+-N.3)."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.runtime.task.task_contract import TaskRetryRecord

# One retry-attempt record: the Task contract owns it (it is persisted in the task summary), the
# retry engine produces and reports the same record instead of a field-for-field copy.
RetryRecord = TaskRetryRecord


@dataclass(frozen=True)
class RetryDecision:
    should_retry: bool
    reason: str = ""
    alternate_agent_id: str | None = None
