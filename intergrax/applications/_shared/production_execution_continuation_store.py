# © Artur Czarnecki. All rights reserved.

"""Production composition-owned durable execution continuation store factory (PROD-Q-R1-DUR-02)."""

from __future__ import annotations

from pathlib import Path

from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationErrorCode,
)
from intergrax.runtime.execution.continuation.durable_serialized_seal_store import (
    MissingContinuationFilePolicy,
    SerializedSealExecutionContinuationStateStore,
    open_serialized_seal_execution_continuation_state_store,
)
from intergrax.runtime.execution.continuation.durable_state_file import (
    ExecutionContinuationDurableStateFilePersistence,
)
from intergrax.runtime.execution.continuation.persistence import build_durable_export_payload_from_maps


def open_production_execution_continuation_state_store(
    state_file: Path,
    *,
    missing_file_policy: MissingContinuationFilePolicy = "fail",
) -> SerializedSealExecutionContinuationStateStore:
    """
    Open the sanctioned serialized-seal continuation store for one production process.

    The caller (composition root / deploy-activate launcher) must supply an explicit
    ``state_file`` path, invoke exactly once per process, and call ``close()`` at
    authorized process shutdown. Single-writer: at most one live process per file.
    Atomic rename only — no power-loss durability claim without separate sync evidence.
    """
    return open_serialized_seal_execution_continuation_state_store(
        state_file,
        missing_file_policy=missing_file_policy,
    )


def initialize_production_execution_continuation_state_file(state_file: Path) -> None:
    """Explicit first-boot step: create an empty state file; never overwrite an existing one."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    store = open_serialized_seal_execution_continuation_state_store(state_file, missing_file_policy="empty")
    try:
        if state_file.exists():
            raise ExecutionContinuationError(
                "durable continuation state file already exists",
                code=ExecutionContinuationErrorCode.STORE_QUERY_FAILED,
            )
        ExecutionContinuationDurableStateFilePersistence(state_file).atomic_write_export_payload(
            build_durable_export_payload_from_maps({}, {})
        )
    finally:
        store.close()


__all__ = [
    "initialize_production_execution_continuation_state_file",
    "MissingContinuationFilePolicy",
    "SerializedSealExecutionContinuationStateStore",
    "open_production_execution_continuation_state_store",
]
