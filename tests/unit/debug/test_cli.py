# © Artur Czarnecki. All rights reserved.

import json

import pytest
from intergrax.debug.cli import main
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.events.trace_bridge import (
    trace_bridge_subject_from_tags,
    trace_event_to_runtime_event,
)
from intergrax.runtime.nexus.tracing.persistence_models import RunMetadata, RunStats
from intergrax.runtime.nexus.tracing.sqlite_run_trace_store import SQLiteRunTraceStore
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent, TraceEvent, TraceLevel
from testing_support.builder import prepare_sqlite_db

pytestmark = pytest.mark.unit

_RUN_ID = "run_0123456789abcdef0123456789abcdef"
_TASK_ID = "task_0123456789abcdef0123456789abcdef"
_BRIDGE_ATTEMPT_ID = "attempt_0123456789abcdef0123456789abcdef"
_BRIDGE_EXECUTION_ID = "exec_0123456789abcdef0123456789abcdef"


def _seed_store(db_path) -> TraceEvent:
    store = SQLiteRunTraceStore(db_path=db_path)
    event = TraceEvent(
        event_id=TraceEvent.new_id(),
        run_id=_RUN_ID,
        seq=1,
        ts_utc="2026-05-27T10:00:00+00:00",
        level=TraceLevel.INFO,
        component=TraceComponent.PLANNER,
        step="task_lifecycle",
        message="task state -> completed",
        tags={
            "task_id": _TASK_ID,
            "task_state": "completed",
            "capability": "echo.basic",
        },
    )
    store.append_event(event)
    store.finalize_run(
        _RUN_ID,
        RunMetadata(
            run_id=_RUN_ID,
            session_id="s1",
            user_id="u1",
            tenant_id="t1",
            started_at_utc="2026-05-27T10:00:00+00:00",
            stats=RunStats(duration_ms=42, llm_usage={}),
        ),
    )
    return event


def test_sqlite_list_runs():
    db_path = prepare_sqlite_db("debug_list_runs.db")
    _seed_store(db_path)
    store = SQLiteRunTraceStore(db_path=db_path)
    runs = store.list_runs("t1", limit=10)
    assert len(runs) == 1
    assert runs[0].run_id == _RUN_ID
    assert runs[0].event_count == 1


def test_debug_cli_list_show_trace(capsys):
    db_path = prepare_sqlite_db("debug_cli.db")
    trace_event = _seed_store(db_path)
    runtime_db = prepare_sqlite_db("debug_cli_runtime_events.db")
    SQLiteRuntimeEventStore(db_path=runtime_db).append(
        trace_event_to_runtime_event(
            trace_event,
            trace_bridge_subject_from_tags(tenant_id="t1", task_id=_TASK_ID),
            run_id=_RUN_ID,
            attempt_id=_BRIDGE_ATTEMPT_ID,
            execution_id=_BRIDGE_EXECUTION_ID,
        ),
        tenant_id="t1",
    )

    assert main(["--db", str(db_path), "tasks", "list", "--tenant", "t1"]) == 0
    out = capsys.readouterr().out
    assert _RUN_ID in out

    assert main(["--db", str(db_path), "tasks", "show", _RUN_ID, "--tenant", "t1"]) == 0
    out = capsys.readouterr().out
    assert "duration_ms: 42" in out

    assert (
        main(
            [
                "--db",
                str(db_path),
                "tasks",
                "trace",
                _RUN_ID,
                "--tenant",
                "t1",
                "--format",
                "json",
                "--runtime",
                "--runtime-events-db",
                str(runtime_db),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_id"] == _RUN_ID
    assert len(payload["trace_events"]) == 1
    assert len(payload["runtime_events"]) == 1


def test_debug_cli_missing_db():
    assert main(["--db", "nonexistent/path/trace.db", "tasks", "list"]) == 1
