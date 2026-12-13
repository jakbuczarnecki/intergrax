# © Artur Czarnecki. All rights reserved.

"""A4-006 CI guard: hook violation events carry the hook context tenant (runs in CI, no ``no_ci``).

The fuller durable tests live in ``test_hook_runtime_guard.py`` and
``test_hook_runtime_guard_error_timeout_durable.py``; both are ``no_ci`` marked, so this small file keeps a
regression of ``_emit_hook_violation`` (tenant lost through ``build_platform_signal_event``) red in CI.
"""

from __future__ import annotations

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
from intergrax.runtime.events.stores.memory_runtime_event_store import InMemoryRuntimeEventStore
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.hook_runtime_guard import invoke_guarded_hook

pytestmark = [pytest.mark.unit, pytest.mark.gate]


async def _blocked_run(tenant_id: str | None) -> tuple[InMemoryRuntimeEventStore, str]:
    store = InMemoryRuntimeEventStore()
    bus = RuntimeEventBus(persistence=store, record_history=False)
    run_id = mint_run_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    ctx = HookContext(
        task_id=mint_task_id(),
        run_id=run_id,
        phase=ExecutionPhase.CONTEXT_BUILDING,
        subject=MiddlewareExecutionSubjectFacet(tenant_id=tenant_id),
        runtime_state={},
    )

    async def _block() -> HookResult:
        return HookResult(action=HookAction.BLOCK, reason="policy_denied")

    try:
        await invoke_guarded_hook(
            hook_name="tenant_probe",
            point=HookPoint.BEFORE_CONTEXT_BUILD,
            ctx=ctx,
            coro_factory=_block,
            timeout_seconds=1.0,
            event_bus=bus,
        )
    finally:
        reset_active_execution_identity(token)
    return store, run_id


@pytest.mark.asyncio
async def test_hook_violation_event_is_stored_under_the_hook_context_tenant() -> None:
    store, run_id = await _blocked_run("tenant-a")
    stored = store.list_positioned_for_run(run_id, tenant_id="tenant-a")
    assert len(stored) == 1
    assert stored[0].event.tenant_id == "tenant-a"
    assert store.list_positioned_for_run(run_id, tenant_id="") == []
    assert store.list_positioned_for_run(run_id, tenant_id="tenant-b") == []


@pytest.mark.asyncio
async def test_hook_violation_without_context_tenant_stays_tenantless() -> None:
    store, run_id = await _blocked_run(None)
    assert len(store.list_positioned_for_run(run_id, tenant_id="")) == 1
    assert store.list_positioned_for_run(run_id, tenant_id="tenant-a") == []


@pytest.mark.asyncio
async def test_hook_violation_in_a_tenant_bound_run_carries_the_runtime_state_tenant() -> None:
    """AFS-W2-09-R2: a context built by the product builder from a tenant-bound runtime state keeps that tenant."""
    from intergrax.runtime.hooks.middleware_context_builders import subject_from_runtime_state

    store = InMemoryRuntimeEventStore()
    bus = RuntimeEventBus(persistence=store, record_history=False)
    run_id = mint_run_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    runtime_state: dict[str, object] = {"tenant_id": "tenant-a", "user_id": "u1"}
    ctx = HookContext(
        task_id=mint_task_id(),
        run_id=run_id,
        phase=ExecutionPhase.CONTEXT_BUILDING,
        subject=subject_from_runtime_state(runtime_state),
        runtime_state=runtime_state,
    )

    async def _block() -> HookResult:
        return HookResult(action=HookAction.BLOCK, reason="policy_denied")

    try:
        await invoke_guarded_hook(
            hook_name="tenant_probe",
            point=HookPoint.BEFORE_CONTEXT_BUILD,
            ctx=ctx,
            coro_factory=_block,
            timeout_seconds=1.0,
            event_bus=bus,
        )
    finally:
        reset_active_execution_identity(token)
    stored = store.list_positioned_for_run(run_id, tenant_id="tenant-a")
    assert [item.event.event_kind for item in stored] == ["platform.hook.hook_blocked"]
    assert stored[0].event.tenant_id == "tenant-a"
    assert store.list_positioned_for_run(run_id, tenant_id="") == []
    assert store.list_positioned_for_run(run_id, tenant_id="tenant-b") == []
