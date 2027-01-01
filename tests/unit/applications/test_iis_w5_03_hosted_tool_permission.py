# © Artur Czarnecki. All rights reserved.

"""IIS-W5-03: in a hosted run only a permitted tool runs, whatever the planner proposes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.contracts.agent_step import StepOutput
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.tool_request import ToolRequest, ToolResponseStatus
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState, ToolCallTrace
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.core.tool_plan import PlannedToolCall, ToolCallPlan
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry.runtime import ToolRegistry
from pydantic import BaseModel
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.unit.applications.iis_hosted_run_support import ECHO, Visits, delegated_task, host

pytestmark = pytest.mark.unit


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int = 1


class _Body:
    def __init__(self) -> None:
        self.ran = 0

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> _Out:
        self.ran += 1
        return _Out()


class _ToolPlanner:
    """A model that proposes the same tools whatever it was told is permitted."""

    def __init__(self, tool_ids: Sequence[str]) -> None:
        self._tool_ids = tuple(tool_ids)
        self.permitted: list[tuple[str, ...] | None] = []

    def plan_tools(
        self,
        input_data: str | list[ChatMessage],
        context: object | None = None,
        *,
        run_id: str,
        allowed_tool_ids: Sequence[str] | None = None,
        tool_choice: object | None = None,
    ) -> ToolPlanDecision:
        self.permitted.append(None if allowed_tool_ids is None else tuple(allowed_tool_ids))
        calls = [
            PlannedToolCall(step_id=f"s{index}", tool_id=tool_id, input=_In())
            for index, tool_id in enumerate(self._tool_ids)
        ]
        return ToolPlanDecision(final_answer=None, tool_plan=ToolCallPlan(calls=calls), messages=[])


def _registry(bodies: dict[str, _Body]) -> ToolRegistry:
    registry = ToolRegistry()
    for tool_id, body in bodies.items():
        registry.register(
            ToolContract(
                tool_id=tool_id,
                name=tool_id,
                description=tool_id,
                input_schema=_In,
                output_schema=_Out,
                error_mapping={},
                side_effects=tool_id.endswith(".write"),
            ),
            body,
        )
    return registry


async def _run(
    tmp_path: Path,
    *,
    planner: _ToolPlanner,
    bodies: dict[str, _Body],
    allowed: list[str],
    request_tool: str,
    request_input: dict[str, object],
) -> list[ToolCallTrace]:
    visits = Visits()
    traces: list[ToolCallTrace] = []

    def with_planner(config: RuntimeConfig) -> RuntimeConfig:
        # The shipped tool invoker stays; only the model's tool planner is scripted.
        return replace(config, tool_planner=planner)

    async def use_tools(ctx: RuntimeExecutionContext) -> StepOutput | None:
        assert ctx.tool_gateway is not None
        response = await ctx.tool_gateway.invoke(
            ToolRequest(tool_name=request_tool, agent_id=ctx.agent_id, input=request_input)
        )
        assert response.status is ToolResponseStatus.SUCCESS, response.error
        state = ctx.metadata["runtime_state"]
        assert isinstance(state, RuntimeState)
        traces.extend(state.tool_traces)
        return None

    visits.configs[ECHO] = with_planner
    visits.acts[ECHO] = use_tools
    visits.allowed_tools[ECHO] = allowed
    hosted = host(tmp_path, visits=visits, delegates=True, tool_registry=_registry(bodies))
    try:
        await hosted.runtime.execution.execute(delegated_task())
    finally:
        hosted.runtime.close()
    return traces


@pytest.mark.asyncio
async def test_a_proposed_tool_outside_the_planned_ones_is_refused_in_a_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    bodies = {tool_id: _Body() for tool_id in ("first.read", "second.read", "other.write")}
    planner = _ToolPlanner(("second.read", "other.write"))

    traces = await _run(
        tmp_path,
        planner=planner,
        bodies=bodies,
        allowed=["first.read", "second.read"],
        request_tool="nexus.capability_plan",
        request_input={"use_tools": True, "tool_ids": ["first.read"]},
    )

    assert planner.permitted == [("first.read",)]
    assert bodies["second.read"].ran == 0
    assert bodies["other.write"].ran == 0
    refused = [trace.tool_name for trace in traces if trace.raw_trace.get("refused") == "tool_not_permitted"]
    assert refused == ["second.read", "other.write"]


@pytest.mark.asyncio
async def test_a_tools_request_that_names_no_tool_offers_the_agent_its_permitted_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    bodies = {tool_id: _Body() for tool_id in ("first.read", "second.read", "third.read")}
    planner = _ToolPlanner(("first.read", "third.read"))

    await _run(
        tmp_path,
        planner=planner,
        bodies=bodies,
        allowed=["first.read", "second.read"],
        request_tool="nexus.tools",
        request_input={},
    )

    assert planner.permitted == [("first.read", "second.read")]
    assert [body.ran for body in bodies.values()] == [1, 0, 0]
