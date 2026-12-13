# © Artur Czarnecki. All rights reserved.

"""Stores wrapping an injected backend derive durability from it (AFS-W2-03-P15)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from intergrax.applications._shared.integrations.persistence import (
    DocumentStoreExecutionIntegrationConfigurationPinningStore,
    DocumentStoreExistingCapabilityConfigurationOpportunityStore,
    KvExecutionIntegrationConfigurationPinningStore,
    KvExistingCapabilityConfigurationOpportunityStore,
)
from intergrax.contracts.attempt_lifecycle import AttemptLifecycleError
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id, mint_task_id
from intergrax.contracts.execution_lineage import build_execution_lineage_attempt_scope
from intergrax.contracts.execution_terminal import ExecutionTerminalError
from intergrax.distributed.contracts.kv_store import DistributedKVStore
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.runtime.execution.attempt_lifecycle.durability_policy import (
    validate_durable_attempt_lifecycle_for_composition,
)
from intergrax.runtime.execution.attempt_lifecycle.persistence import (
    DocumentStoreAttemptLifecycleStore,
    KvAttemptLifecycleStore,
)
from intergrax.runtime.execution.delegated_execution.correlation_composition import (
    resolve_delegated_invocation_correlation_service,
)
from intergrax.runtime.execution.delegated_execution.correlation_persistence import (
    DocumentStoreDelegatedInvocationCorrelationStore,
)
from intergrax.runtime.execution.execution_terminal.durability_policy import (
    validate_durable_execution_terminal_for_composition,
)
from intergrax.runtime.execution.execution_terminal.persistence import (
    CheckpointStoreExecutionTerminalStore,
    DocumentStoreExecutionTerminalStore,
    KvExecutionTerminalStore,
)
from intergrax.runtime.execution.lineage.document_store_persistence import (
    DocumentStoreExecutionLineagePersistence,
)
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    CheckpointResumeEligibility,
    validate_checkpoint_lineage_cross_reference,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from testing_support.integration_configuration_payload_codecs import (
    qualification_integration_configuration_payload_codec_registry,
)
from testing_support.uca6c_process_restart_durable_document_store import (
    ProcessRestartQualificationDocumentStore,
)

pytestmark = pytest.mark.unit


class _KV(DistributedKVStore):
    def __init__(self, durable: bool) -> None:
        self._durable = durable

    @property
    def survives_process_restart(self) -> bool:
        return self._durable

    def get(self, tenant_id: str, key: str) -> bytes | None:
        return None

    def set(self, tenant_id: str, key: str, value: bytes, *, ttl_seconds: int | None = None) -> None:
        return None

    def delete(self, tenant_id: str, key: str) -> None:
        return None

    def compare_and_set(
        self,
        tenant_id: str,
        key: str,
        expected: bytes | None,
        new_value: bytes,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        return True


class _CheckpointCapability:
    """Declares terminal capability and durability explicitly."""

    def __init__(self, durable: object) -> None:
        self.survives_process_restart = durable

    def get_terminal_record(self, *, tenant_id: str, task_id: str) -> None:
        return None

    def put_terminal_record_if_absent(self, record: object) -> bool:
        return True


class _UndeclaredCheckpoint:
    def get_terminal_record(self, *, tenant_id: str, task_id: str) -> None:
        return None

    def put_terminal_record_if_absent(self, record: object) -> bool:
        return True


_KV_STORES = [
    KvExistingCapabilityConfigurationOpportunityStore,
    KvExecutionIntegrationConfigurationPinningStore,
    KvAttemptLifecycleStore,
    KvExecutionTerminalStore,
]
_DOC_STORES = [
    DocumentStoreExistingCapabilityConfigurationOpportunityStore,
    DocumentStoreExecutionIntegrationConfigurationPinningStore,
    DocumentStoreAttemptLifecycleStore,
    DocumentStoreExecutionTerminalStore,
    DocumentStoreDelegatedInvocationCorrelationStore,
]


_NEEDS_CODECS = (
    KvExistingCapabilityConfigurationOpportunityStore,
    DocumentStoreExistingCapabilityConfigurationOpportunityStore,
)


def _build(cls: type, backend: object) -> object:
    if cls in _NEEDS_CODECS:
        return cls(backend, payload_codecs=qualification_integration_configuration_payload_codec_registry())
    return cls(backend)


@pytest.mark.parametrize("cls", _KV_STORES)
def test_kv_backed_store_durability_follows_backend(cls: type) -> None:
    assert _build(cls, _KV(False)).is_durable is False
    assert _build(cls, _KV(True)).is_durable is True


@pytest.mark.parametrize("cls", _DOC_STORES + [DocumentStoreExecutionLineagePersistence])
def test_document_backed_store_durability_follows_backend(cls: type) -> None:
    assert _build(cls, InMemoryDocumentStore()).is_durable is False
    assert _build(cls, ProcessRestartQualificationDocumentStore()).is_durable is True


@pytest.mark.parametrize("declared", [False, 1, "yes", None])
def test_checkpoint_terminal_store_requires_exactly_true(declared: object) -> None:
    assert CheckpointStoreExecutionTerminalStore(_CheckpointCapability(declared)).is_durable is False


def test_checkpoint_terminal_store_undeclared_is_not_durable() -> None:
    assert CheckpointStoreExecutionTerminalStore(_UndeclaredCheckpoint()).is_durable is False


def test_checkpoint_terminal_store_durable_declared() -> None:
    assert CheckpointStoreExecutionTerminalStore(_CheckpointCapability(True)).is_durable is True


def test_sqlite_checkpoint_store_is_durable_and_memory_path_is_not(tmp_path: Path) -> None:
    file_store = SQLiteTaskCheckpointStore(db_path=tmp_path / "cp.db")
    assert CheckpointStoreExecutionTerminalStore(file_store).is_durable is True
    file_store._db_path = ":memory:"  # type: ignore[assignment]
    assert file_store.survives_process_restart is False


def test_attempt_guard_refuses_non_durable_backends() -> None:
    for store in (
        KvAttemptLifecycleStore(_KV(False)),
        DocumentStoreAttemptLifecycleStore(InMemoryDocumentStore()),
    ):
        with pytest.raises(AttemptLifecycleError):
            validate_durable_attempt_lifecycle_for_composition(
                production_mode=True, store=store, agent_retry_max=1, run_retry_max=1
            )
    validate_durable_attempt_lifecycle_for_composition(
        production_mode=True,
        store=DocumentStoreAttemptLifecycleStore(ProcessRestartQualificationDocumentStore()),
        agent_retry_max=1,
        run_retry_max=1,
    )


def test_terminal_guard_refuses_non_durable_backends(tmp_path: Path) -> None:
    checkpoint = SQLiteTaskCheckpointStore(db_path=tmp_path / "cp.db")
    for store in (
        KvExecutionTerminalStore(_KV(False)),
        DocumentStoreExecutionTerminalStore(InMemoryDocumentStore()),
        CheckpointStoreExecutionTerminalStore(_UndeclaredCheckpoint()),
    ):
        with pytest.raises(ExecutionTerminalError):
            validate_durable_execution_terminal_for_composition(
                production_mode=True, checkpoint_store=checkpoint, store=store
            )
    validate_durable_execution_terminal_for_composition(
        production_mode=True,
        checkpoint_store=checkpoint,
        store=CheckpointStoreExecutionTerminalStore(checkpoint),
    )


def test_correlation_guard_refuses_non_durable_document_store_when_required() -> None:
    from intergrax.contracts.delegated_invocation_correlation import (
        DelegatedInvocationCorrelationDurabilityMode,
        DelegatedInvocationCorrelationDurabilityPolicy,
    )

    policy = DelegatedInvocationCorrelationDurabilityPolicy(mode=DelegatedInvocationCorrelationDurabilityMode.REQUIRED)
    with pytest.raises(Exception, match="not durable"):
        resolve_delegated_invocation_correlation_service(
            policy,
            correlation_store=DocumentStoreDelegatedInvocationCorrelationStore(InMemoryDocumentStore()),
        )
    assert (
        resolve_delegated_invocation_correlation_service(
            policy,
            correlation_store=DocumentStoreDelegatedInvocationCorrelationStore(
                ProcessRestartQualificationDocumentStore()
            ),
        )
        is not None
    )


def test_lineage_resume_guard_reads_derived_durability() -> None:
    scope_ids = (mint_task_id(), mint_run_id(), mint_attempt_id())
    checkpoint = SimpleNamespace(
        tenant_id="tenant-a",
        runtime=SimpleNamespace(
            execution_tree=SimpleNamespace(task_id=scope_ids[0]),
            run_id=scope_ids[1],
            attempt_id=scope_ids[2],
        ),
    )
    assert build_execution_lineage_attempt_scope(
        tenant_id="tenant-a", task_id=scope_ids[0], run_id=scope_ids[1], attempt_id=scope_ids[2]
    )
    durable = validate_checkpoint_lineage_cross_reference(
        checkpoint,  # type: ignore[arg-type]
        DocumentStoreExecutionLineagePersistence(ProcessRestartQualificationDocumentStore()),
        require_durable_lineage=True,
    )
    volatile = validate_checkpoint_lineage_cross_reference(
        checkpoint,  # type: ignore[arg-type]
        DocumentStoreExecutionLineagePersistence(InMemoryDocumentStore()),
        require_durable_lineage=True,
    )
    assert durable.eligibility is CheckpointResumeEligibility.REJECT_LINEAGE
    assert volatile.eligibility is CheckpointResumeEligibility.ALLOW_RESUME
