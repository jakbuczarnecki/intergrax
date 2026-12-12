# © Artur Czarnecki. All rights reserved.
"""Iterative tool CE assembly records evidence where the model call requires it (AFS-W3-14).

A primary ``LLM_CALL`` recorded on the active recorder needs a ``CONTEXT_ASSEMBLED`` event there.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.events.active_runtime_event_recorder import (
    bind_active_runtime_event_recorder,
    reset_active_runtime_event_recorder,
)
from intergrax.runtime.nexus.context.iterative_tool_context_assembly import (
    assemble_iterative_tool_planner_messages,
)

pytestmark = pytest.mark.unit


class _CapturingEngine:
    engine_id = "capture"

    def __init__(self) -> None:
        self.event_buses: list[object] = []

    async def assemble(self, request, *, provider_ctx):
        self.event_buses.append(provider_ctx.runtime.event_bus)
        return SimpleNamespace(messages=provider_ctx.runtime.base_messages)


def _state(event_bus: object | None) -> SimpleNamespace:
    return SimpleNamespace(
        run_id="run-1",
        task_id="task-1",
        tenant_id="tenant-1",
        request=SimpleNamespace(workspace_id="ws-1", message="m", metadata={}, agent_id="agent-1"),
        context=SimpleNamespace(config=SimpleNamespace(runtime_event_bus=event_bus)),
        iterative_tool_output_blocks=[],
        skill_prompt_instructions=(),
    )


@pytest.mark.asyncio
async def test_assembly_uses_active_recorder_when_config_has_no_event_bus() -> None:
    engine = _CapturingEngine()
    recorder = object()
    binding = bind_active_runtime_event_recorder(recorder)  # type: ignore[arg-type]
    try:
        await assemble_iterative_tool_planner_messages(_state(None), engine, [ChatMessage(role="user", content="q")])
    finally:
        reset_active_runtime_event_recorder(binding)
    assert engine.event_buses == [recorder]


@pytest.mark.asyncio
async def test_assembly_prefers_configured_event_bus() -> None:
    engine = _CapturingEngine()
    configured = object()
    binding = bind_active_runtime_event_recorder(object())  # type: ignore[arg-type]
    try:
        await assemble_iterative_tool_planner_messages(
            _state(configured), engine, [ChatMessage(role="user", content="q")]
        )
    finally:
        reset_active_runtime_event_recorder(binding)
    assert engine.event_buses == [configured]
