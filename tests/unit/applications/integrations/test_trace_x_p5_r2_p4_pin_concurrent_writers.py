# © Artur Czarnecki. All rights reserved.

"""Interleaved concurrent pin writers: staging derived after the read, no lost update."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from intergrax.applications._shared.integrations.persistence import (
    DocumentStoreExecutionIntegrationConfigurationPinningStore,
    InMemoryExecutionIntegrationConfigurationPinningStore,
    KvExecutionIntegrationConfigurationPinningStore,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_run_id, mint_task_id
from intergrax.integrations.contracts.execution_integration_configuration_pin_record import (
    ExecutionIntegrationConfigurationRequirementRecoveryStaging,
)
from intergrax.integrations.contracts.execution_integration_configuration_pinning import (
    ExecutionIntegrationConfigurationPinningError,
)
from intergrax.integrations.execution_integration_configuration_pin_reconciliation import (
    pin_with_reconcile,
)
from intergrax.utils.attribute_access import optional
from tests.unit.applications.integrations.test_trace_x_p5_r2_p2_persistence import (
    _EXEC,
    InMemoryConditionalDocumentStore,
    InMemoryKVStore,
    _provenance_configured_adopted,
    _subject,
)

pytestmark = pytest.mark.unit


def _staging(label: str) -> ExecutionIntegrationConfigurationRequirementRecoveryStaging:
    return ExecutionIntegrationConfigurationRequirementRecoveryStaging(
        requirement_boundary_prepared_at=datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC),
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        correlation_id=label,
    )


class _InterleavingStore:
    """Runs a rival writer right after the first subject-row read of the wrapped store."""

    def __init__(self, inner: Any, *, after_first_read: Any) -> None:
        self._inner = inner
        self._after_first_read = after_first_read
        self.events: list[str] = []

    def read_pin_record(self, **kwargs: Any) -> Any:
        result = self._inner.read_pin_record(**kwargs)
        self.events.append("read")
        hook, self._after_first_read = self._after_first_read, None
        if hook is not None:
            hook()
            self.events.append("rival_write")
        return result

    def pin(self, **kwargs: Any) -> None:
        self.events.append("pin")
        self._inner.pin(**kwargs)

    def __getattr__(self, name: str) -> Any:
        return optional(self._inner, name)


def _stores() -> list[Any]:
    return [
        InMemoryExecutionIntegrationConfigurationPinningStore(),
        KvExecutionIntegrationConfigurationPinningStore(InMemoryKVStore()),
        DocumentStoreExecutionIntegrationConfigurationPinningStore(InMemoryConditionalDocumentStore()),
    ]


def test_candidate_staging_is_derived_after_the_store_read() -> None:
    subject = _subject()
    provenance = _provenance_configured_adopted()
    for inner in _stores():
        store = _InterleavingStore(inner, after_first_read=None)
        pin_with_reconcile(
            pinning_store=store,
            subject=subject,
            provenance=provenance,
            candidate_staging=lambda: (store.events.append("build"), _staging("a"))[1],
        )
        assert store.events == ["read", "build", "pin"]


def test_candidate_staging_not_built_when_row_exists() -> None:
    subject = _subject()
    provenance = _provenance_configured_adopted()
    stored = _staging("stored")
    for store in _stores():
        store.pin(subject=subject, provenance=provenance, requirement_recovery_staging=stored)
        built: list[str] = []

        def factory() -> ExecutionIntegrationConfigurationRequirementRecoveryStaging:
            built.append("x")
            return _staging("never")

        pin_with_reconcile(
            pinning_store=store,
            subject=subject,
            provenance=provenance,
            candidate_staging=factory,
        )
        assert built == []
        record = store.read_pin_record(tenant_id=provenance.tenant_id, execution_id=_EXEC, subject=subject)
        assert record.requirement_recovery_staging == stored


def test_interleaved_writers_do_not_lose_the_first_update() -> None:
    subject = _subject()
    provenance = _provenance_configured_adopted()
    winner = _staging("winner")
    loser = _staging("loser")
    for inner in _stores():
        store = _InterleavingStore(
            inner,
            after_first_read=lambda inner=inner: inner.pin(
                subject=subject, provenance=provenance, requirement_recovery_staging=winner
            ),
        )
        # Writer A read "no row"; writer B then commits; A's differing write must conflict.
        with pytest.raises(ExecutionIntegrationConfigurationPinningError):
            pin_with_reconcile(
                pinning_store=store,
                subject=subject,
                provenance=provenance,
                candidate_staging=loser,
            )
        assert store.events == ["read", "rival_write", "pin"]
        record = inner.read_pin_record(tenant_id=provenance.tenant_id, execution_id=_EXEC, subject=subject)
        assert record.requirement_recovery_staging == winner
