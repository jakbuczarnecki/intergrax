# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""T-IGX-180-A: host-configured recurrence wired into the harness host scheduler composition."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from intergrax.applications._shared import harness_host_auxiliary_wiring as host_wiring
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
)
from intergrax.runtime.execution.host_task import HostTaskExecutionPort
from intergrax.runtime.long_running.execution_tree_checkpoint import (
    ExecutionCheckpointEntry,
    ExecutionCheckpointStatus,
    ExecutionTreeSnapshot,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.recurrence import RecurrenceError, RecurrenceStartResult
from intergrax.runtime.long_running.recurrence_source import ENV_SCHEDULER_RECURRENCE_RULES_FILE
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.notifications.adapters.logging_adapter import LoggingNotificationAdapter
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.utils.time_provider import SystemTimeProvider

pytestmark = pytest.mark.unit

TENANT = "t-rec"
TOKEN = "token-rec"
_FAR_FUTURE = "2999-01-01T00:00:00+00:00"


def _paused_checkpoint() -> TaskCheckpoint:
    task_id = mint_task_id()
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    task = Task(
        tenant_id=TENANT,
        user_id="u1",
        message="recurring",
        task_id=task_id,
        options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True)),
    )
    task.state = TaskState.WAITING_FOR_RESOURCES
    runtime = RuntimeCheckpoint(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_tree=ExecutionTreeSnapshot(
            task_id=task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            entries=[
                ExecutionCheckpointEntry(
                    execution_id=mint_execution_id(),
                    parent_execution_id=None,
                    status=ExecutionCheckpointStatus.RUNNING,
                ),
            ],
        ),
    )
    return TaskCheckpoint(
        task_id=task_id,
        tenant_id=TENANT,
        resume_token=TOKEN,
        task_state=TaskState.WAITING_FOR_RESOURCES,
        task_snapshot=task.model_dump(mode="json"),
        progress_message="awaiting",
        created_at_utc=SystemTimeProvider.utc_now().isoformat(),
        runtime=runtime,
    )


def _rule(task_id: str, *, start: datetime, rule_id: str = "rule-1", interval: int = 60) -> dict[str, object]:
    return {
        "rule_id": rule_id,
        "tenant_id": TENANT,
        "task_id": task_id,
        "resume_token": TOKEN,
        "interval_seconds": interval,
        "start_utc": start.isoformat(),
    }


def _port() -> AsyncMock:
    port = AsyncMock(spec=HostTaskExecutionPort)
    port.execute = AsyncMock(
        return_value=TaskResult(
            task_id="task-1",
            state=TaskState.COMPLETED,
            success=True,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        ),
    )
    return port


@pytest.fixture
def no_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_wiring, "resolve_harness_host_execution_terminal", lambda _runtime: None)


def _wire(store: SQLiteTaskCheckpointStore, port: AsyncMock, **kwargs: object):
    return host_wiring.wire_harness_host_long_running_scheduler(
        object(),  # runtime: only consumed by the patched execution-terminal resolver
        checkpoint_store=store,
        host_execution=port,
        poll_interval_seconds=1.0,
        notification_adapter=LoggingNotificationAdapter(),
        **kwargs,
    )


def _pending(store: SQLiteTaskCheckpointStore):
    return store.list_due(before_utc_iso=_FAR_FUTURE)


@pytest.mark.asyncio
async def test_env_configured_rule_schedules_occurrences_through_host_composition(
    tmp_path: Path, no_terminal: None
) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    checkpoint = _paused_checkpoint()
    store.save(checkpoint)
    start = datetime.now(UTC) - timedelta(seconds=30)
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(json.dumps([_rule(checkpoint.task_id, start=start)]), encoding="utf-8")
    port = _port()

    wiring = _wire(store, port, environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: str(rules_file)})

    assert wiring is not None
    assert wiring.recurrence_starts == ((TENANT, "rule-1", RecurrenceStartResult.STARTED),)
    first = _pending(store)
    assert len(first) == 1
    assert first[0].task_id == checkpoint.task_id

    assert await wiring.scheduler.tick(now=datetime.now(UTC)) == 1
    port.execute.assert_awaited_once()
    successors = _pending(store)
    assert len(successors) == 1
    assert successors[0].schedule_id != first[0].schedule_id
    assert datetime.fromisoformat(successors[0].run_at_utc) > datetime.now(UTC)

    # Restarting the host composition is idempotent: the chain is not started twice.
    again = _wire(store, _port(), environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: str(rules_file)})
    assert again is not None
    assert again.recurrence_starts == ((TENANT, "rule-1", RecurrenceStartResult.ALREADY_EXISTS),)


def test_explicit_rules_win_over_env(tmp_path: Path, no_terminal: None) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    start = datetime.now(UTC) + timedelta(hours=1)
    wiring = _wire(
        store,
        _port(),
        recurrence_rules=[_rule(mint_task_id(), start=start, rule_id="explicit")],
        environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: str(tmp_path / "missing.json")},
    )
    assert wiring is not None
    assert [rule_id for _, rule_id, _ in wiring.recurrence_starts] == ["explicit"]
    assert len(_pending(store)) == 1


def test_unconfigured_host_schedules_nothing(tmp_path: Path, no_terminal: None) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    wiring = _wire(store, _port(), environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: "  "})
    assert wiring is not None
    assert wiring.recurrence_starts == ()
    assert _pending(store) == []
    assert _wire(store, _port(), environ={}, enabled=False) is None


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        json.dumps({"rule_id": "x"}),
        json.dumps([{"rule_id": "bad rule"}]),
        json.dumps([42]),
    ],
)
def test_invalid_rules_file_fails_closed(tmp_path: Path, no_terminal: None, payload: str) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(payload, encoding="utf-8")
    with pytest.raises(RecurrenceError):
        _wire(store, _port(), environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: str(rules_file)})
    assert _pending(store) == []


def test_invalid_rule_values_fail_closed_before_any_occurrence(tmp_path: Path, no_terminal: None) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    start = datetime.now(UTC)
    valid = _rule(mint_task_id(), start=start, rule_id="ok")
    invalid = _rule(mint_task_id(), start=start, rule_id="zero", interval=0)
    with pytest.raises(RecurrenceError):
        _wire(store, _port(), recurrence_rules=[valid, invalid], environ={})
    duplicate = dict(valid)
    with pytest.raises(RecurrenceError, match="duplicate"):
        _wire(store, _port(), recurrence_rules=[valid, duplicate], environ={})
    assert _pending(store) == []


def test_non_array_rules_file_error_names_the_file(tmp_path: Path, no_terminal: None) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(json.dumps({"rule_id": "x"}), encoding="utf-8")
    with pytest.raises(RecurrenceError) as excinfo:
        _wire(store, _port(), environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: str(rules_file)})
    assert str(excinfo.value) == f"recurrence rules file must contain a JSON array: {rules_file}"
    assert _pending(store) == []


def test_missing_rules_file_and_disabled_scheduler_fail_closed(tmp_path: Path, no_terminal: None) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "rec.db")
    with pytest.raises(RecurrenceError, match="not readable"):
        _wire(store, _port(), environ={ENV_SCHEDULER_RECURRENCE_RULES_FILE: str(tmp_path / "absent.json")})
    rule = _rule(mint_task_id(), start=datetime.now(UTC))
    with pytest.raises(RecurrenceError, match="disabled"):
        _wire(store, _port(), recurrence_rules=[rule], environ={}, enabled=False)
    assert _pending(store) == []
