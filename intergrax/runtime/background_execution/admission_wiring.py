# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Composition helpers for background execution re-entry admission (P0C-7)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from intergrax.contracts.attempt_lifecycle import AttemptLifecycleError
from intergrax.contracts.execution_terminal import ExecutionTerminalError, ExecutionTerminalStore
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.background_execution.identity_persistence import (
    BackgroundExecutionIdentityPersistence,
    wire_background_execution_identity_persistence,
)
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    wire_attempt_lifecycle_store,
)
from intergrax.runtime.execution.attempt_lifecycle.durability_policy import (
    DURABLE_ATTEMPT_LIFECYCLE_REQUIRED_MSG,
)
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    wire_execution_terminal_store,
)
from intergrax.runtime.execution.execution_terminal.durability_policy import (
    DURABLE_EXECUTION_TERMINAL_REQUIRED_MSG,
)

_LOG = logging.getLogger(__name__)

VOLATILE_BACKGROUND_ADMISSION_WARNING = (
    "background execution admission runs on volatile attempt/terminal stores "
    "(explicit development-only opt-out); attempt and terminal state is lost on restart"
)


@dataclass(frozen=True, slots=True)
class BackgroundExecutionAdmissionDependencies:
    """Immutable dependency bundle for canonical background re-entry admission."""

    identity_persistence: BackgroundExecutionIdentityPersistence
    attempt_lifecycle: AttemptLifecycleService
    execution_terminal: ExecutionTerminalService


def validate_background_execution_admission_durability(
    deps: BackgroundExecutionAdmissionDependencies,
    *,
    allow_volatile_development_stores: bool = False,
) -> None:
    """Fail closed when production background re-entry lacks durable authorities.

    ``allow_volatile_development_stores`` is an explicit caller opt-out for a
    development-only composition; ``is_durable`` is never altered.
    """
    attempt_durable = deps.attempt_lifecycle.store.is_durable
    terminal_durable = deps.execution_terminal.store.is_durable
    if allow_volatile_development_stores:
        if not (attempt_durable and terminal_durable):
            _LOG.warning(VOLATILE_BACKGROUND_ADMISSION_WARNING)
        return
    if not attempt_durable:
        raise AttemptLifecycleError(DURABLE_ATTEMPT_LIFECYCLE_REQUIRED_MSG)
    if not terminal_durable:
        raise ExecutionTerminalError(DURABLE_EXECUTION_TERMINAL_REQUIRED_MSG)


def wire_background_execution_admission_dependencies(
    *,
    kv_store: DistributedKVStore | None = None,
    document_store: DocumentStore | None = None,
    execution_terminal_store: ExecutionTerminalStore | None = None,
    allow_volatile_development_stores: bool = False,
) -> BackgroundExecutionAdmissionDependencies:
    """Platform composition boundary for background worker re-entry authorities."""
    if kv_store is not None and document_store is not None:
        raise ValueError(
            "wire_background_execution_admission_dependencies accepts kv_store or document_store, not both",
        )
    if kv_store is None and document_store is None:
        raise ValueError(
            "wire_background_execution_admission_dependencies requires kv_store or document_store",
        )
    terminal_store = execution_terminal_store or wire_execution_terminal_store(
        kv_store=kv_store,
        document_store=document_store,
    )
    deps = BackgroundExecutionAdmissionDependencies(
        identity_persistence=wire_background_execution_identity_persistence(
            kv_store=kv_store,
            document_store=document_store,
        ),
        attempt_lifecycle=AttemptLifecycleService(
            wire_attempt_lifecycle_store(
                kv_store=kv_store,
                document_store=document_store,
            ),
        ),
        execution_terminal=ExecutionTerminalService(terminal_store),
    )
    validate_background_execution_admission_durability(
        deps,
        allow_volatile_development_stores=allow_volatile_development_stores,
    )
    return deps
