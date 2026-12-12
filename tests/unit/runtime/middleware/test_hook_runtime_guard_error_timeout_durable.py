# © Artur Czarnecki. All rights reserved.

"""AFS-PRD05: per-kind durable read-back for hook_error and hook_timeout.

Same strict path as the hook_blocked durable test (RuntimeEventBus with a
validating persistence port), but on a SQLite store that is closed and
reopened before the event is read.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.middleware_hook_semantics import MiddlewareExecutionSubjectFacet
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.payload_registry import validate_payload_envelope
from intergrax.runtime.events.payloads.platform_families import (
    PlatformHookViolationKind,
    PlatformHookViolationPayloadV1,
)
from intergrax.runtime.events.schema_guard import assert_runtime_event_schema
from intergrax.runtime.events.stores.sqlite_runtime_event_store import SQLiteRuntimeEventStore
from intergrax.runtime.events.validating_evidence_persistence_port import (
    ValidatingEvidencePersistencePort,
)
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.hook_runtime_guard import invoke_guarded_hook

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


_TENANT = "tenant-a"


async def _run_failing_hook(db_path: Path, *, mode: str, tenant_id: str | None = _TENANT):
    store = SQLiteRuntimeEventStore(db_path=db_path)
    bus = RuntimeEventBus(persistence=store, record_history=False)
    assert isinstance(bus.persistence, ValidatingEvidencePersistencePort)
    run_id = mint_run_id()
    task_id = mint_task_id()
    execution_id = mint_execution_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
    )
    ctx = HookContext(
        task_id=task_id,
        run_id=run_id,
        phase=ExecutionPhase.CONTEXT_BUILDING,
        subject=MiddlewareExecutionSubjectFacet(tenant_id=tenant_id),
        runtime_state={},
    )

    async def _fail() -> HookResult:
        if mode == "timeout":
            await asyncio.sleep(0.5)
            return HookResult()
        raise ValueError("hook exploded")

    try:
        result = await invoke_guarded_hook(
            hook_name=f"demo_{mode}",
            point=HookPoint.BEFORE_CONTEXT_BUILD,
            ctx=ctx,
            coro_factory=_fail,
            timeout_seconds=0.01 if mode == "timeout" else 1.0,
            event_bus=bus,
        )
    finally:
        reset_active_execution_identity(token)
    return result, run_id, task_id, execution_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "kind", "violation", "reason_prefix"),
    [
        ("error", "platform.hook.hook_error", PlatformHookViolationKind.ERROR, "hook_error:"),
        ("timeout", "platform.hook.hook_timeout", PlatformHookViolationKind.TIMEOUT, "hook_timeout:"),
    ],
)
async def test_hook_error_and_timeout_durable_after_store_reopen(
    tmp_path: Path,
    mode: str,
    kind: str,
    violation: PlatformHookViolationKind,
    reason_prefix: str,
) -> None:
    db_path = tmp_path / "events.sqlite3"
    result, run_id, task_id, execution_id = await _run_failing_hook(db_path, mode=mode)
    assert result.action is HookAction.BLOCK
    assert result.reason is not None and result.reason.startswith(reason_prefix)

    # Fresh store instance over the same file: nothing is served from memory.
    reopened = SQLiteRuntimeEventStore(db_path=db_path)
    stored = reopened.list_positioned_for_run(run_id, tenant_id=_TENANT)
    assert len(stored) == 1
    event = stored[0].event
    assert event.event_kind == kind
    assert event.run_id == run_id
    assert event.task_id == task_id
    assert event.execution_id == execution_id
    assert_runtime_event_schema(event)
    typed = validate_payload_envelope(event.payload)
    assert isinstance(typed, PlatformHookViolationPayloadV1)
    assert typed.violation_kind is violation
    assert typed.hook_name == f"demo_{mode}"
    assert typed.source_execution_phase is ExecutionPhase.CONTEXT_BUILDING

    # Tenant identity as persisted: the hook context's authoritative subject tenant.
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT tenant_id, run_id, event_id FROM runtime_events WHERE run_id = ?",
            (run_id,),
        ).fetchall()
    assert rows == [(_TENANT, run_id, event.event_id)]
    assert event.tenant_id == _TENANT
    assert reopened.list_positioned_for_run(run_id, tenant_id="") == []
    assert reopened.list_positioned_for_run(run_id, tenant_id="other-tenant") == []


@pytest.mark.asyncio
async def test_hook_violation_without_context_tenant_keeps_the_tenantless_contract(tmp_path: Path) -> None:
    """No tenant on the hook subject: nothing is invented; the event is stored under the empty tenant scope."""
    db_path = tmp_path / "events.sqlite3"
    _, run_id, _, _ = await _run_failing_hook(db_path, mode="error", tenant_id=None)

    reopened = SQLiteRuntimeEventStore(db_path=db_path)
    assert len(reopened.list_positioned_for_run(run_id, tenant_id="")) == 1
    assert reopened.list_positioned_for_run(run_id, tenant_id=_TENANT) == []
