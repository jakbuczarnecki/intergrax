# © Artur Czarnecki. All rights reserved.

"""AFS-W3-19 FRZ-TEN-02 / FRZ-TEN-07: events emitted at a boundary carry the active tenant."""

from __future__ import annotations

import asyncio

import pytest
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.runtime_event import RuntimeEvent
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.tool_request import ToolRequest
from intergrax.runtime.events.active_runtime_event_recorder import (
    bind_active_runtime_event_recorder,
    reset_active_runtime_event_recorder,
)
from intergrax.runtime.events.context_skill_recording import record_skill_import_failed

pytestmark = [pytest.mark.unit]


class _Bus:
    def __init__(self) -> None:
        self.events: list[RuntimeEvent] = []

    def record(self, event: RuntimeEvent) -> None:
        self.events.append(event)


class _Emitter:
    def __init__(self) -> None:
        self.events: list[RuntimeEvent] = []

    async def emit(self, event: RuntimeEvent) -> None:
        self.events.append(event)


def _context(emitter: _Emitter, *, tenant: str | None) -> RuntimeExecutionContext:
    return RuntimeExecutionContext(
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        agent_id="agent-1",
        event_emitter=emitter,
        canonical_request_identity=RequestIdentity(tenant_id=tenant) if tenant else None,
    )


def test_tool_boundary_events_carry_the_request_identity_tenant() -> None:
    emitter = _Emitter()
    ctx = _context(emitter, tenant="tenant-a")
    asyncio.run(ctx.invoke_tool(ToolRequest(tool_name="t", agent_id="agent-1")))
    assert len(emitter.events) == 2
    assert {event.tenant_id for event in emitter.events} == {"tenant-a"}


def test_tool_boundary_event_without_identity_stays_unscoped_not_defaulted() -> None:
    emitter = _Emitter()
    ctx = _context(emitter, tenant=None)
    asyncio.run(ctx.invoke_tool(ToolRequest(tool_name="t", agent_id="agent-1")))
    assert {event.tenant_id for event in emitter.events} == {None}


def test_skill_boundary_event_carries_the_active_tenant() -> None:
    bus = _Bus()
    task_id, run_id = mint_task_id(), mint_run_id()
    token = bind_active_execution_identity(
        run_id=run_id, attempt_id=mint_attempt_id(), execution_id=mint_execution_id(), task_id=task_id
    )
    binding = bind_active_runtime_event_recorder(bus, tenant_id="tenant-b")
    try:
        record_skill_import_failed(bus, source="s", reason="r", task_id=task_id, run_id=run_id)
    finally:
        reset_active_runtime_event_recorder(binding)
        reset_active_execution_identity(token)
    assert [event.tenant_id for event in bus.events] == ["tenant-b"]
