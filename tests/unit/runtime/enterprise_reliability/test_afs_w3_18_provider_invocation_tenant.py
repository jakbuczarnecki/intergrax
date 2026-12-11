# © Artur Czarnecki. All rights reserved.

"""AFS-W3-18 / KR-37: provider invocation records and stores are tenant-bound."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.provider_invocation import (
    ProviderInvocation,
    ProviderInvocationOutcome,
    ProviderInvocationStatus,
)
from intergrax.contracts.provider_invocation_store import (
    ProviderInvocationConflictError,
    ProviderInvocationOutcomeConflictError,
    ProviderInvocationPersistenceError,
    ProviderInvocationStore,
)
from intergrax.runtime.enterprise_reliability.sqlite_provider_invocation_store import (
    SQLiteProviderInvocationStore,
)
from intergrax.runtime.governance.orchestration_consequential_effect_reliability_boundary import (
    ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary,
)
from pydantic import ValidationError
from testing_support.orchestration.orchestration_consequential_effect_reliability_doubles import (
    DurableTestProviderInvocationStore,
)

from governed_contractor_application.host.stores import InMemoryProviderInvocationStore

pytestmark = pytest.mark.unit

_T0 = datetime(2026, 1, 1, tzinfo=UTC)
_STORES = ("sqlite", "host_memory", "test_double")


def _invocation_fields(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "invocation_id": "inv-1",
        "tenant_id": "tenant-a",
        "provider_id": "provider",
        "operation": "operation",
        "task_id": "task",
        "run_id": "run",
        "request_digest": "digest",
        "started_at": _T0,
    }
    fields.update(overrides)
    return fields


def _outcome(tenant_id: str = "tenant-a") -> ProviderInvocationOutcome:
    return ProviderInvocationOutcome(
        invocation_id="inv-1",
        tenant_id=tenant_id,
        status=ProviderInvocationStatus.SUCCEEDED,
        completed_at=_T0,
    )


def _store(kind: str, tmp_path: Path) -> ProviderInvocationStore:
    if kind == "sqlite":
        return SQLiteProviderInvocationStore(tmp_path / "pis.sqlite")
    if kind == "host_memory":
        return InMemoryProviderInvocationStore()
    return DurableTestProviderInvocationStore()


@pytest.mark.parametrize("tenant_id", [None, "", "   "])
def test_invocation_and_outcome_require_a_tenant(tenant_id: str | None) -> None:
    fields = _invocation_fields(tenant_id=tenant_id)
    if tenant_id is None:
        del fields["tenant_id"]
    with pytest.raises(ValidationError):
        ProviderInvocation(**fields)
    outcome_fields = _outcome().model_dump()
    if tenant_id is None:
        del outcome_fields["tenant_id"]
    else:
        outcome_fields["tenant_id"] = tenant_id
    with pytest.raises(ValidationError):
        ProviderInvocationOutcome.model_validate(outcome_fields)


@pytest.mark.parametrize("kind", _STORES)
def test_another_tenant_cannot_read_intent_or_outcome(kind: str, tmp_path: Path) -> None:
    store = _store(kind, tmp_path)
    invocation = ProviderInvocation(**_invocation_fields())
    store.put_invocation(invocation)
    store.put_outcome(_outcome())

    assert store.get_invocation("inv-1", tenant_id="tenant-a") == invocation
    assert store.get_outcome("inv-1", tenant_id="tenant-a") == _outcome()
    assert store.get_invocation("inv-1", tenant_id="tenant-b") is None
    assert store.get_outcome("inv-1", tenant_id="tenant-b") is None


@pytest.mark.parametrize("kind", _STORES)
def test_another_tenant_cannot_claim_or_complete_an_invocation(kind: str, tmp_path: Path) -> None:
    store = _store(kind, tmp_path)
    store.put_invocation(ProviderInvocation(**_invocation_fields()))

    with pytest.raises(ProviderInvocationConflictError):
        store.insert_invocation_if_absent(
            ProviderInvocation(**_invocation_fields(tenant_id="tenant-b")),
        )
    with pytest.raises(ProviderInvocationOutcomeConflictError):
        store.put_outcome(_outcome("tenant-b"))
    assert store.get_outcome("inv-1", tenant_id="tenant-a") is None


def test_sqlite_tenant_isolation_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "pis.sqlite"
    first = SQLiteProviderInvocationStore(path)
    first.put_invocation(ProviderInvocation(**_invocation_fields()))
    first.close()

    reopened = SQLiteProviderInvocationStore(path)

    assert reopened.get_invocation("inv-1", tenant_id="tenant-b") is None
    assert reopened.get_invocation("inv-1", tenant_id="tenant-a") is not None


def test_sqlite_store_without_tenant_columns_fails_closed(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "pis.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE provider_invocation_store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE provider_invocation_intents "
        "(invocation_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        "CREATE TABLE provider_invocation_outcomes "
        "(invocation_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        "INSERT INTO provider_invocation_store_meta VALUES ('schema_version', '1');",
    )
    conn.commit()
    conn.close()

    with pytest.raises(ProviderInvocationPersistenceError, match="unsupported"):
        SQLiteProviderInvocationStore(path)


def test_orchestration_boundary_has_no_default_tenant() -> None:
    with pytest.raises(TypeError):
        ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary(
            store=DurableTestProviderInvocationStore(),
            clock=lambda: _T0,
        )
    with pytest.raises(ValueError, match="tenant_id"):
        ProviderInvocationOrchestrationConsequentialEffectReliabilityBoundary(
            store=DurableTestProviderInvocationStore(),
            clock=lambda: _T0,
            tenant_id="  ",
        )
