# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-0 persistence contract for long-running task checkpoints (§26, §42.9)."""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.scheduled_resume import (
    ScheduledResumePersistence,
)
from intergrax.runtime.long_running.scheduler_claim import SchedulerActionClaim


class TaskCheckpointReader(ABC):
    """Read-only checkpoint access for debug surfaces and resume workflows."""

    @abstractmethod
    def list_for_task(self, task_id: str, tenant_id: str) -> list[TaskCheckpoint]: ...

    @abstractmethod
    def get_latest(self, task_id: str, tenant_id: str) -> TaskCheckpoint | None: ...

    @abstractmethod
    def get_by_token(
        self,
        task_id: str,
        tenant_id: str,
        resume_token: str,
    ) -> TaskCheckpoint | None: ...

    @abstractmethod
    def list_paused(self, *, tenant_id: str | None = None) -> list[TaskCheckpoint]:
        """Latest checkpoint per task where state is a long-running pause; ``tenant_id`` narrows to one tenant."""
        ...


class TaskCheckpointPersistence(TaskCheckpointReader, ScheduledResumePersistence, ABC):
    """Append-only checkpoint store with optional scheduler tables."""

    @abstractmethod
    def save(
        self,
        checkpoint: TaskCheckpoint,
        *,
        expected_revision: int | None = None,
    ) -> TaskCheckpoint:
        """
        Persist checkpoint with revision compare-and-set.

        Create: ``expected_revision=None`` when no checkpoint exists for the stream.
        Update: ``expected_revision=N`` succeeds only when canonical revision is ``N``.
        """
        ...


class SchedulerLedger(ABC):
    """Atomic ownership ledger for scheduler actions (human timeout path)."""

    @abstractmethod
    def has_action(self, ledger_key: str) -> bool:
        """Returns True when the action completed durably."""
        ...

    @abstractmethod
    def claim_action(
        self,
        ledger_key: str,
        owner_id: str,
        lease_seconds: int,
        *,
        action: str,
    ) -> SchedulerActionClaim | None:
        """
        Atomically acquire ownership for one scheduler action.

        Returns None when action is completed, actively owned, or uncertain.
        """
        ...

    @abstractmethod
    def complete_action(self, claim: SchedulerActionClaim) -> None:
        """Fence-validated durable completion for a claimed scheduler action."""
        ...


@runtime_checkable
class ProcessRestartDurableCheckpointStore(Protocol):
    """Checkpoint store that declares whether its rows survive process termination."""

    @property
    def survives_process_restart(self) -> bool:
        """When True, a new client instance can reload the same logical dataset."""


def checkpoint_store_survives_process_restart(checkpoint_store: object) -> bool:
    """True only when the store declares ``survives_process_restart`` as exactly True."""
    if isinstance(checkpoint_store, ProcessRestartDurableCheckpointStore):
        return checkpoint_store.survives_process_restart is True
    return False


def require_tenant_filter(*methods: Callable[..., object]) -> None:
    """Fail at composition when a host bound to a tenant is given a store method without ``tenant_id``."""
    missing = [
        method.__qualname__
        for method in methods
        if not any(
            parameter.name == "tenant_id" or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(method).parameters.values()
        )
    ]
    if missing:
        raise ValueError(f"a host bound to a tenant needs a tenant_id filter on: {', '.join(missing)}")
