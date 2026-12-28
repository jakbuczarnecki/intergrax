# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-SCH2: the gaps an independent check found in the scheduler host-tenant binding."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.runtime.execution.execution_terminal.persistence import InMemoryExecutionTerminalStore
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.long_running.paused_row_isolation import UNREADABLE_PAUSED_CHECKPOINT_LOG_CODE
from intergrax.runtime.long_running.postgresql_task_checkpoint_store import PostgreSQLTaskCheckpointStore
from intergrax.runtime.long_running.recurrence import RecurrenceError
from intergrax.runtime.long_running.scheduler import LongRunningScheduler
from intergrax.runtime.long_running.scheduler_claim import ScheduledResumeCancellationError
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.long_running.uncertain_reconciler import UncertainOutcome, UncertainReconciler
from intergrax.runtime.long_running.wiring import wire_long_running_scheduler_with_host_execution
from tests.unit.runtime.long_running.test_scheduler_host_tenant import (
    _claimed_uncertain,
    _due,
    _expired_approval,
    _FilterIgnoringStore,
    _Host,
    _rows,
    _rule,
    _Session,
)

pytestmark = pytest.mark.unit

_A, _B = "tenant-a", "tenant-b"


def _sqlite(tmp_path: Path) -> SQLiteTaskCheckpointStore:
    return SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")


def _execute(store: SQLiteTaskCheckpointStore, sql: str, params: tuple[object, ...]) -> None:
    with sqlite3.connect(store._db_path) as conn:
        conn.execute(sql, params)


@pytest.mark.asyncio
async def test_unreadable_foreign_paused_row_is_neither_read_nor_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _sqlite(tmp_path)
    foreign = _expired_approval(store, _B)
    _execute(store, "UPDATE task_checkpoints SET task_snapshot_json = ? WHERE tenant_id = ?", ("{broken", _B))

    with caplog.at_level(logging.DEBUG):
        assert await _Host(store, _A).tick(datetime.now(UTC) + timedelta(hours=1)) == 0

    assert store.list_paused(tenant_id=_A) == []
    assert UNREADABLE_PAUSED_CHECKPOINT_LOG_CODE not in caplog.text
    assert foreign.task_id not in caplog.text


@pytest.mark.asyncio
async def test_malformed_foreign_due_row_is_not_quarantined(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    foreign = _due(store, _B)
    _execute(
        store,
        "UPDATE scheduled_resumes SET resume_metadata_json = ? WHERE schedule_id = ?",
        ('{"authority": "x"}', foreign.schedule_id),
    )

    assert await _Host(store, _A).tick() == 0

    assert _rows(store, "SELECT status FROM scheduled_resumes") == [("pending",)]


def test_claim_action_expires_only_the_requested_ledger_key(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    foreign = store.claim_action("timeout:foreign", "b", -60, action="human_timeout")
    assert foreign is not None

    assert store.claim_action("timeout:own", "a", 60, action="human_timeout") is not None

    # The foreign owner's completion is not recorded as a lost lease.
    store.complete_action(foreign)
    assert store.has_action("timeout:foreign")


def test_claim_action_still_notices_a_lost_lease_of_the_requested_key(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    assert store.claim_action("timeout:k", "a", -60, action="human_timeout") is not None

    assert store.claim_action("timeout:k", "b", 60, action="human_timeout") is None

    assert _rows(store, "SELECT status FROM scheduler_ledger") == [("uncertain",)]


def test_padded_tenant_rows_are_listed_and_resolved_by_the_bound_host(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    schedule_id = _claimed_uncertain(store, f" {_A} ")

    assert [entry.schedule_id for entry in store.list_uncertain(10, tenant_id=_A)] == [schedule_id]
    assert store.resolve_uncertain(
        schedule_id, expected_fence=0, outcome=UncertainOutcome.NOT_STARTED_PROVEN, tenant_id=_A
    )


def test_uncertain_listing_filter_excludes_another_tenant_on_its_own(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    own = _claimed_uncertain(store, _A)
    _claimed_uncertain(store, _B)

    assert [entry.schedule_id for entry in store.list_uncertain(10, tenant_id=_A)] == [own]


def test_resolve_filter_refuses_another_tenant_on_its_own(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    foreign = _claimed_uncertain(store, _B)

    assert not store.resolve_uncertain(
        foreign, expected_fence=0, outcome=UncertainOutcome.NOT_STARTED_PROVEN, tenant_id=_A
    )

    assert _rows(store, "SELECT status FROM scheduled_resumes") == [("uncertain",)]


class _ResolveIgnoringStore(_FilterIgnoringStore):
    def resolve_uncertain(self, schedule_id, *, expected_fence, outcome, tenant_id=None):
        return super().resolve_uncertain(schedule_id, expected_fence=expected_fence, outcome=outcome)


def test_reconciler_own_row_check_excludes_another_tenant_on_its_own(tmp_path: Path) -> None:
    store = _ResolveIgnoringStore(db_path=tmp_path / "t.db")
    _claimed_uncertain(store, _B)
    evidence = MagicMock()

    assert UncertainReconciler(store, evidence, tenant_id=_A).reconcile_once(datetime.now(UTC)) == ()

    assert evidence.mock_calls == []


def test_bound_scheduler_refuses_to_schedule_a_foreign_tenant(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    scheduler = _Host(store, _A).scheduler

    with pytest.raises(PermissionError) as refused:
        scheduler.schedule_resume(
            task_id="task_x", tenant_id=_B, resume_token="t", run_at_utc=datetime.now(UTC).isoformat()
        )

    assert _A not in str(refused.value)
    assert _rows(store, "SELECT schedule_id FROM scheduled_resumes") == []


def test_bound_scheduler_refuses_a_padded_id_of_its_own_tenant(tmp_path: Path) -> None:
    """The checkpoint lookup is exact, so a padded row would complete without a resume."""
    store = _sqlite(tmp_path)
    scheduler = _Host(store, _A).scheduler

    with pytest.raises(PermissionError):
        scheduler.schedule_resume(
            task_id="task_x", tenant_id=f" {_A} ", resume_token="t", run_at_utc=datetime.now(UTC).isoformat()
        )

    assert _rows(store, "SELECT schedule_id FROM scheduled_resumes") == []


class _NoPausedFilterStore(SQLiteTaskCheckpointStore):
    def list_paused(self):
        return super().list_paused()


class _NoClaimFilterStore(SQLiteTaskCheckpointStore):
    def claim_due(self, *, before_utc_iso, owner_id, lease_seconds, limit=100):
        return super().claim_due(
            before_utc_iso=before_utc_iso, owner_id=owner_id, lease_seconds=lease_seconds, limit=limit
        )


class _NoUncertainFilterStore(SQLiteTaskCheckpointStore):
    def list_uncertain(self, limit):
        return super().list_uncertain(limit)


class _NoResolveFilterStore(SQLiteTaskCheckpointStore):
    def resolve_uncertain(self, schedule_id, *, expected_fence, outcome):
        return super().resolve_uncertain(schedule_id, expected_fence=expected_fence, outcome=outcome)


_STORES_WITHOUT_THE_PARAMETER = [
    _NoPausedFilterStore,
    _NoClaimFilterStore,
    _NoUncertainFilterStore,
    _NoResolveFilterStore,
]


def _wire(store: SQLiteTaskCheckpointStore, tenant_id: str | None):
    return wire_long_running_scheduler_with_host_execution(
        checkpoint_store=store,
        host_execution=MagicMock(),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
        host_tenant_id=tenant_id,
    )


@pytest.mark.parametrize("store_type", _STORES_WITHOUT_THE_PARAMETER)
def test_bound_host_with_a_store_without_the_parameter_fails_at_wiring(
    tmp_path: Path, store_type: type[SQLiteTaskCheckpointStore]
) -> None:
    with pytest.raises(ValueError, match="tenant_id filter"):
        _wire(store_type(db_path=tmp_path / "t.db"), _A)


@pytest.mark.asyncio
@pytest.mark.parametrize("store_type", _STORES_WITHOUT_THE_PARAMETER)
async def test_unbound_host_keeps_working_with_a_store_without_the_parameter(
    tmp_path: Path, store_type: type[SQLiteTaskCheckpointStore]
) -> None:
    wiring = _wire(store_type(db_path=tmp_path / "t.db"), None)
    assert wiring is not None
    assert isinstance(wiring.scheduler, LongRunningScheduler)

    assert await wiring.scheduler.tick() == 0


@pytest.mark.parametrize("tenant_id", [None, " tenant-a "])
def test_postgresql_tenant_sql_of_the_read_and_reconcile_statements(tenant_id: str | None) -> None:
    """SQL text and parameters only; no PostgreSQL server is involved."""
    session = _Session()

    class _Provider:
        @contextmanager
        def transaction(self):
            yield session

        connection = transaction

    store = object.__new__(PostgreSQLTaskCheckpointStore)
    store._provider = _Provider()
    store.list_paused(tenant_id=tenant_id)
    store.list_uncertain(5, tenant_id=tenant_id)

    for sql, params in session.statements:
        assert sql.count("%s") == len(params)
        if tenant_id is None:
            assert "tenant_id) = %s" not in sql
        else:
            assert "AND TRIM(tenant_id) = %s" in sql
            assert _A in params


class _WriteSession(_Session):
    """Records statements of a write path: no existing row, one row updated."""

    rowcount = 1

    def fetchone(self) -> None:
        return None


def _recording_postgresql_store(session: _Session) -> PostgreSQLTaskCheckpointStore:
    class _Provider:
        @contextmanager
        def transaction(self):
            yield session

    store = object.__new__(PostgreSQLTaskCheckpointStore)
    store._provider = _Provider()
    return store


def test_postgresql_claim_action_expires_only_the_requested_ledger_key() -> None:
    """SQL text and parameters only; no PostgreSQL server is involved."""
    session = _WriteSession()

    _recording_postgresql_store(session).claim_action("timeout:own", "a", 60, action="human_timeout")

    expire_sql, expire_params = session.statements[0]
    assert expire_sql.startswith("UPDATE scheduler_ledger SET status = %s WHERE")
    assert expire_sql.endswith("AND ledger_key = %s")
    assert expire_sql.count("%s") == len(expire_params)
    assert expire_params[-1] == "timeout:own"


@pytest.mark.parametrize("tenant_id", [None, " tenant-a "])
def test_postgresql_resolve_uncertain_is_scoped_to_the_host_tenant(tenant_id: str | None) -> None:
    """SQL text and parameters only; no PostgreSQL server is involved."""
    session = _WriteSession()

    assert _recording_postgresql_store(session).resolve_uncertain(
        "schedule-1", expected_fence=3, outcome=UncertainOutcome.NOT_STARTED_PROVEN, tenant_id=tenant_id
    )

    ((sql, params),) = session.statements
    assert sql.count("%s") == len(params)
    assert params[1:4] == ("schedule-1", "uncertain", 3)
    if tenant_id is None:
        assert "tenant_id) = %s" not in sql
        assert len(params) == 4
    else:
        assert sql.endswith("AND TRIM(tenant_id) = %s")
        assert params[4:] == (_A,)


def test_bound_host_refuses_a_rule_with_a_padded_id_of_its_own_tenant(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)

    with pytest.raises(RecurrenceError):
        wire_long_running_scheduler_with_host_execution(
            checkpoint_store=store,
            host_execution=MagicMock(),
            recurrence_rules=[_rule(f" {_A} ", "padded")],
            host_tenant_id=_A,
        )

    assert _rows(store, "SELECT schedule_id FROM scheduled_resumes") == []


def test_due_listing_is_narrowed_to_the_requested_tenant(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    own, padded, foreign = _due(store, _A), _due(store, f" {_A} "), _due(store, _B)
    now = datetime.now(UTC).isoformat()

    listed = {entry.schedule_id for entry in store.list_due(before_utc_iso=now, tenant_id=_A)}

    assert listed == {own.schedule_id, padded.schedule_id}
    assert foreign.schedule_id in {entry.schedule_id for entry in store.list_due(before_utc_iso=now)}


def test_cancel_with_a_tenant_filter_does_not_find_another_tenants_row(tmp_path: Path) -> None:
    store = _sqlite(tmp_path)
    own, foreign = _due(store, _A), _due(store, _B)

    with pytest.raises(ScheduledResumeCancellationError, match="not found"):
        store.cancel(foreign.schedule_id, tenant_id=_A)
    store.cancel(own.schedule_id, tenant_id=_A)

    assert sorted(_rows(store, "SELECT tenant_id, status FROM scheduled_resumes")) == [
        (_A, "cancelled"),
        (_B, "pending"),
    ]


@pytest.mark.parametrize("tenant_id", [None, " tenant-a "])
def test_postgresql_due_listing_and_cancel_are_scoped_to_the_tenant(tenant_id: str | None) -> None:
    """SQL text and parameters only; no PostgreSQL server is involved."""
    session = _WriteSession()
    store = _recording_postgresql_store(session)
    store._provider.connection = store._provider.transaction

    store.list_due(before_utc_iso=datetime.now(UTC).isoformat(), tenant_id=tenant_id)
    with pytest.raises(ScheduledResumeCancellationError):
        store.cancel("schedule-1", tenant_id=tenant_id)

    for sql, params in session.statements:
        assert sql.count("%s") == len(params)
        if tenant_id is None:
            assert "tenant_id) = %s" not in sql
        else:
            assert "AND TRIM(tenant_id) = %s" in sql
            assert _A in params
