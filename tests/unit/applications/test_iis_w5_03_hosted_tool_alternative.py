# © Artur Czarnecki. All rights reserved.

"""IIS-W5-03: in a hosted run a bad tool output is rejected and a permitted alternative answers."""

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
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.tools.core.contracts import ToolContract
from intergrax.tools.core.tool_plan import PlannedToolCall, ToolCallPlan
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry.runtime import ToolRegistry
from pydantic import BaseModel
from testing_support.application_environment_test_support import stub_environment_llm_adapter
from tests.unit.applications.iis_hosted_run_support import ECHO, Visits, delegated_task, host

pytestmark = pytest.mark.unit


_PLANNED = 42


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int


def _positive(arguments: BaseModel, output: BaseModel) -> str | None:
    assert isinstance(output, _Out)
    return None if output.result > 0 else "result_not_positive"


class _Source:
    """The outside world: one read source that remembers what it was asked."""

    def __init__(self, result: int) -> None:
        self._result = result
        self.asked: list[int] = []

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> _Out:
        assert isinstance(request.input, _In)
        self.asked.append(request.input.value)
        return _Out(result=self._result)


class _ToolPlanner:
    """The model: asks the first source only, with an argument no other path uses."""

    def plan_tools(
        self,
        input_data: str | list[ChatMessage],
        context: object | None = None,
        *,
        run_id: str,
        allowed_tool_ids: Sequence[str] | None = None,
        tool_choice: object | None = None,
    ) -> ToolPlanDecision:
        call = PlannedToolCall(step_id="s1", tool_id="first.read", input=_In(value=_PLANNED))
        return ToolPlanDecision(final_answer=None, tool_plan=ToolCallPlan(calls=[call]), messages=[])


def _registry(first: _Source, second: _Source) -> ToolRegistry:
    registry = ToolRegistry()
    for tool_id, source in (("first.read", first), ("second.read", second)):
        registry.register(
            ToolContract(
                tool_id=tool_id,
                name=tool_id,
                description=tool_id,
                input_schema=_In,
                output_schema=_Out,
                error_mapping={},
                side_effects=False,
                category="lookup",
                result_invariants=(_positive,),
            ),
            source,
        )
    return registry


@pytest.mark.asyncio
async def test_a_rejected_result_is_replaced_by_the_permitted_alternative_in_a_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_environment_llm_adapter(monkeypatch)
    first, second = _Source(result=0), _Source(result=7)
    registry = _registry(first, second)
    visits = Visits()
    answered: list[tuple[str, int]] = []

    def with_planner(config: RuntimeConfig) -> RuntimeConfig:
        # The shipped tool invoker stays; only the model's tool planner is scripted.
        return replace(config, tool_planner=_ToolPlanner())

    async def use_tools(ctx: RuntimeExecutionContext) -> StepOutput | None:
        assert ctx.tool_gateway is not None
        response = await ctx.tool_gateway.invoke(
            ToolRequest(
                tool_name="nexus.capability_plan",
                agent_id=ctx.agent_id,
                input={"use_tools": True, "tool_ids": ["first.read", "second.read"]},
            )
        )
        assert response.status is ToolResponseStatus.SUCCESS, response.error
        state = ctx.metadata["runtime_state"]
        assert isinstance(state, RuntimeState)
        for trace in state.tool_traces:
            replaced = trace.raw_trace.get("replaced_attempts")
            if replaced:
                assert isinstance(replaced, list)
                answered.append((trace.tool_name, len(replaced)))
                assert trace.success
        return None

    visits.configs[ECHO] = with_planner
    visits.acts[ECHO] = use_tools
    visits.allowed_tools[ECHO] = ["first.read", "second.read"]
    hosted = host(tmp_path, visits=visits, delegates=True, tool_registry=registry)
    try:
        await hosted.runtime.execution.execute(delegated_task())
    finally:
        hosted.runtime.close()

    # The planned call was rejected and the alternative got that same call; it was never planned.
    assert answered == [("second.read", 1)]
    assert _PLANNED in first.asked
    assert second.asked.count(_PLANNED) == 1
