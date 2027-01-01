# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-SCH: a scheduler bound to a host tenant acts only on rows of that tenant."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.agent_decision import AgentDecisionType, HumanRequest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.runtime.execution.execution_terminal.persistence import InMemoryExecutionTerminalStore
from intergrax.runtime.execution.execution_terminal.service import ExecutionTerminalService
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.human.pause import HumanPauseCoordinator
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.postgresql_task_checkpoint_store import PostgreSQLTaskCheckpointStore
from intergrax.runtime.long_running.recurrence import RecurrenceError, RecurrenceRule
from intergrax.runtime.long_running.scheduled_resume import ScheduledResume
from intergrax.runtime.long_running.scheduler import HostTaskResumeExecutor, LongRunningScheduler
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.long_running.wiring import wire_long_running_scheduler_with_host_execution
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import TaskState
from tests.qualification.sched_01.test_sched_01_gates import (
    _ok_result,
    _paused_checkpoint,
    _RecordingNotifier,
)

pytestmark = pytest.mark.unit

_A, _B = "tenant-a", "tenant-b"


class _FilterIgnoringStore(SQLiteTaskCheckpointStore):
    """A store that accepts the tenant filter and does not apply it."""

    def claim_due(self, *, tenant_id: str | None = None, **kwargs: Any):
        return super().claim_due(**kwargs)

    def list_uncertain(self, limit: int, *, tenant_id: str | None = None):
        return super().list_uncertain(limit)


class _Host:
    """One scheduler over a shared store, with its own execution port and notification channel."""

    def __init__(self, store: SQLiteTaskCheckpointStore, tenant_id: str | None) -> None:
        self.port = AsyncMock(spec=HostTaskExecutionPort)
        self.port.execute = AsyncMock(return_value=_ok_result())
        self.notifier = _RecordingNotifier()
        self.enricher = MagicMock(side_effect=lambda task: task)
        self.scheduler = LongRunningScheduler(
            store,
            HostTaskResumeExecutor(self.port, task_enricher=self.enricher),
            schedule_store=store,
            ledger=store,
            notification_adapter=self.notifier,
            owner_id=f"host-{tenant_id}",
            host_tenant_id=tenant_id,
        )

    async def tick(self, now: datetime | None = None) -> int:
        return await self.scheduler.tick(now=now or datetime.now(UTC))

    def assert_no_effect(self) -> None:
        self.port.execute.assert_not_awaited()
        self.enricher.assert_not_called()
        assert self.notifier.messages == []


def _rows(store: SQLiteTaskCheckpointStore, sql: str) -> list[tuple[Any, ...]]:
    with sqlite3.connect(store._db_path) as conn:
        return conn.execute(sql).fetchall()


def _schedule_rows(store: SQLiteTaskCheckpointStore) -> list[tuple[Any, ...]]:
    return _rows(store, "SELECT status, fence, started_count, started_fence, owner_id FROM scheduled_resumes")


def _ledger_rows(store: SQLiteTaskCheckpointStore) -> list[tuple[Any, ...]]:
    return _rows(store, "SELECT ledger_key FROM scheduler_ledger")


def _due(store: SQLiteTaskCheckpointStore, tenant_id: str, *, age_seconds: int = 1) -> ScheduledResume:
    checkpoint = _paused_checkpoint(task_id=mint_task_id(), tenant_id=tenant_id)
    store.save(checkpoint)
    return store.schedule(
        ScheduledResume(
            task_id=checkpoint.task_id,
            tenant_id=tenant_id,
            resume_token=checkpoint.resume_token,
            run_at_utc=(datetime.now(UTC) - timedelta(seconds=age_seconds)).isoformat(),
        )
    )


def _expired_approval(store: SQLiteTaskCheckpointStore, tenant_id: str) -> TaskCheckpoint:
    base = _paused_checkpoint(task_id=mint_task_id(), tenant_id=tenant_id)
    task = Task.model_validate(base.task_snapshot)
    HumanPauseCoordinator.apply_pause(
        task,
        AgentExecutionResult(
            agent_id="hitl",
            run_id="run_host_tenant",
            status=AgentExecutionStatus.NEEDS_INPUT,
            human_request=HumanRequest(
                request_id="hr_1",
                prompt="Approve?",
                timeout_seconds=60,
                default_on_timeout=AgentDecisionType.FAIL,
            ),
        ),
        pause_id="pause_1",
    )
    task.state = TaskState.WAITING_FOR_HUMAN
    checkpoint = base.model_copy(update={"task_state": task.state, "task_snapshot": task.model_dump(mode="json")})
    store.save(checkpoint)
    return checkpoint


@pytest.mark.asyncio
async def test_foreign_host_leaves_a_due_row_untouched_and_the_owner_runs_it_once(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    _due(store, _B)
    host_a, host_b = _Host(store, _A), _Host(store, f" {_B} ")

    assert await host_a.tick() == 0
    host_a.assert_no_effect()
    assert _schedule_rows(store) == [("pending", 0, 0, None, None)]
    assert _ledger_rows(store) == []

    assert await host_b.tick() == 1
    assert await host_b.tick() == 0
    host_b.port.execute.assert_awaited_once()
    assert len(host_b.notifier.messages) == 1


@pytest.mark.asyncio
async def test_foreign_rows_do_not_starve_a_limited_batch(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    for _ in range(3):
        _due(store, _B, age_seconds=60)
    own = _due(store, _A)
    claims = store.claim_due(
        before_utc_iso=datetime.now(UTC).isoformat(), owner_id="a", lease_seconds=60, limit=2, tenant_id=_A
    )
    assert [claim.schedule_id for claim in claims] == [own.schedule_id]


def test_foreign_claim_does_not_expire_another_tenants_lease(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    _due(store, _B)
    now = datetime.now(UTC).isoformat()
    store.claim_due(before_utc_iso=now, owner_id="b", lease_seconds=-60)

    assert store.claim_due(before_utc_iso=now, owner_id="a", lease_seconds=60, tenant_id=_A) == []
    assert _schedule_rows(store)[0][0] == "running"


@pytest.mark.asyncio
async def test_foreign_host_does_not_apply_an_expired_human_timeout(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    _expired_approval(store, _B)
    host_a, host_b = _Host(store, _A), _Host(store, _B)
    late = datetime.now(UTC) + timedelta(hours=1)

    assert await host_a.tick(late) == 0
    host_a.assert_no_effect()
    assert _ledger_rows(store) == []

    assert await host_b.tick(late) == 1
    host_b.port.execute.assert_awaited_once()
    assert len(_ledger_rows(store)) == 1


@pytest.mark.asyncio
async def test_store_that_ignores_the_filter_causes_no_foreign_effect(tmp_path: Path) -> None:
    store = _FilterIgnoringStore(db_path=tmp_path / "t.db")
    _due(store, _B)
    host_a, host_b = _Host(store, _A), _Host(store, _B)

    # More ticks than the release cap: the hand-back must not count against it.
    for _ in range(8):
        assert await host_a.tick() == 0
        host_a.assert_no_effect()
        status, _fence, started_count, started_fence, owner = _schedule_rows(store)[0]
        assert (status, started_count, started_fence, owner) == ("pending", 0, None, None)
    assert _ledger_rows(store) == []

    assert await host_b.tick() == 1
    host_b.port.execute.assert_awaited_once()


@pytest.mark.asyncio
async def test_scheduler_without_a_host_tenant_is_unchanged(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    _due(store, _A)
    _due(store, _B)
    host = _Host(store, "  ")

    assert host.scheduler.host_tenant_id is None
    assert await host.tick() == 2


def _claimed_uncertain(store: SQLiteTaskCheckpointStore, tenant_id: str) -> str:
    entry = _due(store, tenant_id)
    with sqlite3.connect(store._db_path) as conn:
        conn.execute("UPDATE scheduled_resumes SET status = 'uncertain' WHERE schedule_id = ?", (entry.schedule_id,))
    return entry.schedule_id


@pytest.mark.asyncio
@pytest.mark.parametrize("store_type", [SQLiteTaskCheckpointStore, _FilterIgnoringStore])
async def test_reconciler_ignores_rows_of_another_tenant(
    tmp_path: Path, store_type: type[SQLiteTaskCheckpointStore]
) -> None:
    store = store_type(db_path=tmp_path / "t.db")
    own, foreign = _claimed_uncertain(store, _A), _claimed_uncertain(store, _B)
    wiring = wire_long_running_scheduler_with_host_execution(
        checkpoint_store=store,
        host_execution=MagicMock(),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
        host_tenant_id=_A,
    )
    assert wiring is not None

    await wiring.scheduler.tick(now=datetime.now(UTC) - timedelta(hours=1))

    status = dict(_rows(store, "SELECT schedule_id, status FROM scheduled_resumes"))
    assert status[own] == "pending"
    assert status[foreign] == "uncertain"


def _rule(tenant_id: str, rule_id: str) -> RecurrenceRule:
    return RecurrenceRule(
        rule_id=rule_id,
        tenant_id=tenant_id,
        task_id=mint_task_id(),
        resume_token="token-1",
        interval_seconds=60,
        start_utc=datetime.now(UTC).isoformat(),
    )


def test_recurrence_rule_of_another_tenant_fails_at_wiring(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    with pytest.raises(RecurrenceError) as refused:
        wire_long_running_scheduler_with_host_execution(
            checkpoint_store=store,
            host_execution=MagicMock(),
            recurrence_rules=[_rule(_A, "own"), _rule(_B, "foreign")],
            host_tenant_id=_A,
        )
    assert _B not in str(refused.value)
    assert _schedule_rows(store) == []


class _Session:
    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[object, ...]]] = []

    def execute(self, sql: str, params: tuple[object, ...] = ()) -> _Session:
        self.statements.append((" ".join(sql.split()), tuple(params)))
        return self

    def fetchall(self) -> list[object]:
        return []


@pytest.mark.parametrize("tenant_id", [None, " tenant-a "])
def test_postgresql_claim_sql_scopes_both_statements_to_the_host_tenant(tenant_id: str | None) -> None:
    """SQL text and parameters only; no PostgreSQL server is involved."""
    session = _Session()

    class _Provider:
        @contextmanager
        def transaction(self):
            yield session

    store = object.__new__(PostgreSQLTaskCheckpointStore)
    store._provider = _Provider()
    store.claim_due(
        before_utc_iso=datetime.now(UTC).isoformat(),
        owner_id="o",
        lease_seconds=60,
        limit=7,
        tenant_id=tenant_id,
    )

    (expire_sql, expire_params), (select_sql, select_params) = session.statements
    if tenant_id is None:
        assert "tenant_id" not in expire_sql and "tenant_id" not in select_sql
        assert (len(expire_params), len(select_params), select_params[-1]) == (3, 3, 7)
    else:
        assert "AND TRIM(tenant_id) = %s" in expire_sql and "AND TRIM(tenant_id) = %s" in select_sql
        assert expire_params[-1] == _A
        assert select_params[-2:] == (_A, 7)
    assert expire_sql.count("%s") == len(expire_params)
    assert select_sql.count("%s") == len(select_params)


@pytest.mark.asyncio
async def test_a_bound_scheduler_reports_the_due_rows_of_other_tenants_once_at_start(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    foreign = [_due(store, _B), _due(store, _B)]
    _due(store, _A)
    host = _Host(store, _A)
    host.scheduler._run_loop = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="intergrax.runtime.long_running.scheduler"):
        for _ in range(2):
            await host.scheduler.start()
            await host.scheduler.stop()

    [record] = caplog.records
    message = record.getMessage()
    assert message.startswith("scheduled_resume_due_outside_host_tenant: 2 ")
    for row in foreign:
        assert row.task_id not in message and row.schedule_id not in message and row.resume_token not in message
    assert _B not in message


@pytest.mark.asyncio
@pytest.mark.parametrize("host_tenant", [None, _B], ids=["unbound", "only-own-rows"])
async def test_no_report_without_due_rows_outside_the_host_tenant(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, host_tenant: str | None
) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    _due(store, _B)
    host = _Host(store, host_tenant)
    host.scheduler._run_loop = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="intergrax.runtime.long_running.scheduler"):
        await host.scheduler.start()
        await host.scheduler.stop()

    assert caplog.records == []


@pytest.mark.asyncio
async def test_a_report_cut_off_by_its_limit_without_foreign_rows_says_it_is_incomplete(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("intergrax.runtime.long_running.scheduler._FOREIGN_DUE_REPORT_LIMIT", 2)
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "t.db")
    _due(store, _A)
    _due(store, _A)
    _due(store, _B)
    host = _Host(store, _A)
    host.scheduler._run_loop = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="intergrax.runtime.long_running.scheduler"):
        await host.scheduler.start()
        await host.scheduler.stop()

    [record] = caplog.records
    assert record.getMessage().startswith("scheduled_resume_due_outside_host_tenant: check incomplete")
    assert _B not in record.getMessage()
