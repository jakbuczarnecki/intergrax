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
    ProviderInvocationStoreError,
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


def _legacy_v1_database(path: Path) -> None:
    """A pre-tenant (schema 1) store holding one intent and one outcome without tenant identity."""
    import sqlite3

    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE provider_invocation_store_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "CREATE TABLE provider_invocation_intents "
        "(invocation_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        "CREATE TABLE provider_invocation_outcomes "
        "(invocation_id TEXT PRIMARY KEY, payload TEXT NOT NULL);"
        "INSERT INTO provider_invocation_store_meta VALUES ('schema_version', '1');",
    )
    legacy_payload = (
        '{"schema_version":"provider_invocation.v1","invocation_id":"inv-legacy","provider_id":"provider",'
        '"operation":"operation","task_id":"task","run_id":"run","request_digest":"digest",'
        '"started_at":"2026-01-01T00:00:00Z"}'
    )
    conn.execute("INSERT INTO provider_invocation_intents VALUES (?, ?)", ("inv-legacy", legacy_payload))
    conn.execute("INSERT INTO provider_invocation_outcomes VALUES (?, ?)", ("inv-legacy", "{}"))
    conn.commit()
    conn.close()


def test_legacy_schema_is_migrated_and_legacy_rows_are_never_returned(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "pis.sqlite"
    _legacy_v1_database(path)

    store = SQLiteProviderInvocationStore(path)

    for tenant in ("tenant-a", "tenant-b"):
        assert store.get_invocation("inv-legacy", tenant_id=tenant) is None
        assert store.get_outcome("inv-legacy", tenant_id=tenant) is None
    raw = sqlite3.connect(path)
    version = raw.execute("SELECT value FROM provider_invocation_store_meta WHERE key = 'schema_version'").fetchone()
    raw.close()
    assert version == ("2",)
    store.close()
    reopened = SQLiteProviderInvocationStore(path)
    assert reopened.get_invocation("inv-legacy", tenant_id="tenant-a") is None


def test_legacy_rows_cannot_be_claimed_or_completed_by_any_tenant(tmp_path: Path) -> None:
    path = tmp_path / "pis.sqlite"
    _legacy_v1_database(path)
    store = SQLiteProviderInvocationStore(path)

    with pytest.raises(ProviderInvocationConflictError):
        store.insert_invocation_if_absent(
            ProviderInvocation(**_invocation_fields(invocation_id="inv-legacy")),
        )
    with pytest.raises(ProviderInvocationOutcomeConflictError):
        store.put_outcome(_outcome().model_copy(update={"invocation_id": "inv-legacy"}))
    store.put_invocation(ProviderInvocation(**_invocation_fields(invocation_id="inv-new")))
    assert store.get_invocation("inv-new", tenant_id="tenant-a") is not None


@pytest.mark.parametrize("tenant_id", ["", "   "])
def test_sqlite_reads_fail_closed_without_a_tenant(tenant_id: str, tmp_path: Path) -> None:
    path = tmp_path / "pis.sqlite"
    _legacy_v1_database(path)
    store = SQLiteProviderInvocationStore(path)

    with pytest.raises(ProviderInvocationStoreError, match="tenant_id"):
        store.get_invocation("inv-legacy", tenant_id=tenant_id)
    with pytest.raises(ProviderInvocationStoreError, match="tenant_id"):
        store.get_outcome("inv-legacy", tenant_id=tenant_id)


def test_sqlite_store_with_an_unknown_schema_version_fails_closed(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "pis.sqlite"
    _legacy_v1_database(path)
    conn = sqlite3.connect(path)
    conn.execute("UPDATE provider_invocation_store_meta SET value = '99' WHERE key = 'schema_version'")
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
