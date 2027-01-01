# © Artur Czarnecki. All rights reserved.

"""IIS-W8-05: expired task memory stays unreadable and an authorized trace read works."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.agent_runtime_governance import (
    GovernanceAuditEvent,
    ToolAuthorizationDecisionState,
    mint_governance_audit_event_id,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.contracts.memory_write_policy import MemoryWritePolicy
from intergrax.contracts.persisted_run_trace import RunMetadata, RunStats
from intergrax.runtime.agent_governance.audit import InMemoryGovernanceAuditSink
from intergrax.runtime.agent_governance.audit_read import InMemoryGovernanceAuditReadAdapter
from intergrax.runtime.nexus.tracing.in_memory_trace_store import InMemoryRunTraceStore
from intergrax.runtime.nexus.tracing.trace_models import TraceComponent, TraceEvent, TraceLevel
from intergrax.runtime.task_memory.memory_view import PolicyScopedMemoryView
from intergrax.runtime.task_memory.stores.memory_task_memory_store import InMemoryTaskMemoryStore
from testing_support.builder import (
    build_runtime_execution_context_for_tests,
    canonical_run_id_for_tests,
    canonical_task_id_for_tests,
)

pytestmark = pytest.mark.unit


_TENANT = "t1"
_TASK_SEED = "iis-w8-05"
_NAMESPACE = "stm:notes"
_NOW = datetime(2026, 12, 26, tzinfo=UTC)


def _view(store: InMemoryTaskMemoryStore) -> PolicyScopedMemoryView:
    context = build_runtime_execution_context_for_tests(seed=_TASK_SEED, tenant_id=_TENANT)
    return PolicyScopedMemoryView(context, store, retention_days=30)


async def _aged_record(store: InMemoryTaskMemoryStore, view: PolicyScopedMemoryView, *, days: int) -> None:
    await view.write(_NAMESPACE, "k", {"note": "kept"})
    record = store.get(
        tenant_id=_TENANT, task_id=canonical_task_id_for_tests(_TASK_SEED), namespace=_NAMESPACE, key="k"
    )
    assert record is not None
    stamp = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    store.put(record.model_copy(update={"updated_at_utc": stamp}))


@pytest.mark.asyncio
@pytest.mark.parametrize(("days", "expected"), [(1, {"note": "kept"}), (31, None)], ids=["fresh", "expired"])
async def test_expired_record_is_not_read_or_listed(days: int, expected: dict[str, str] | None) -> None:
    store = InMemoryTaskMemoryStore()
    view = _view(store)
    await _aged_record(store, view, days=days)

    assert await view.read(_NAMESPACE, "k") == expected
    assert [record.value for record in await view.list(_NAMESPACE)] == ([] if expected is None else [expected])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("days", "expected"), [(1, {"note": "kept", "other": "new"}), (31, {"other": "new"})], ids=["fresh", "expired"]
)
async def test_merge_write_does_not_revive_expired_content(days: int, expected: dict[str, str]) -> None:
    store = InMemoryTaskMemoryStore()
    view = _view(store)
    await _aged_record(store, view, days=days)

    await view.write(_NAMESPACE, "k", {"other": "new"}, policy=MemoryWritePolicy.MERGE)

    assert await view.read(_NAMESPACE, "k") == expected


@pytest.mark.asyncio
async def test_deleted_record_is_not_readable() -> None:
    view = _view(InMemoryTaskMemoryStore())
    await view.write(_NAMESPACE, "k", {"note": "kept"})

    assert await view.delete(_NAMESPACE, "k")

    assert await view.read(_NAMESPACE, "k") is None
    assert await view.list(_NAMESPACE) == []


def test_owner_tenant_reads_its_own_trace() -> None:
    store = InMemoryRunTraceStore()
    store.append_event(
        TraceEvent(
            event_id="ev-1",
            run_id="run-1",
            seq=1,
            ts_utc=_NOW.isoformat(),
            level=TraceLevel.INFO,
            component=TraceComponent.TOOLS,
            step="step",
            message="diagnostic message",
        )
    )
    stats = RunStats(
        duration_ms=1,
        llm_usage={},
    )
    store.finalize_run(
        "run-1",
        RunMetadata(
            run_id="run-1",
            session_id="session-1",
            user_id="u1",
            tenant_id=_TENANT,
            started_at_utc=_NOW.isoformat(),
            stats=stats,
        ),
    )

    run = store.read_run("run-1", _TENANT)

    assert [(event.event_id, event.message) for event in run.events] == [("ev-1", "diagnostic message")]


def test_owner_tenant_reads_its_own_audit_events() -> None:
    execution_id = mint_execution_id()
    sink = InMemoryGovernanceAuditSink()
    sink.record(
        GovernanceAuditEvent(
            event_id=mint_governance_audit_event_id(),
            tenant_id=_TENANT,
            execution_id=execution_id,
            run_id=canonical_run_id_for_tests(_TASK_SEED),
            attempt_id=mint_attempt_id(),
            task_id=canonical_task_id_for_tests(_TASK_SEED),
            agent_id="agent-1",
            capability="tool.invoke",
            tool_id="rag.retrieve",
            decision=ToolAuthorizationDecisionState.ALLOW,
            policy_results=(),
            timestamp=_NOW,
        )
    )
    adapter = InMemoryGovernanceAuditReadAdapter(sink)

    page = adapter.list_audit_events_for_execution(tenant_id=_TENANT, execution_id=execution_id, limit=10)

    assert page == sink.events
