# © Artur Czarnecki. All rights reserved.

"""IIS-W5-03: a tool outside the loop's allow-list never runs, whichever pattern asks for it."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from unittest.mock import MagicMock

import pytest
from intergrax.context.bootstrap import materialize_context_plugin_registry
from intergrax.contracts.runtime_error_code import RuntimeErrorCode
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.native_tool_choice import NativeToolChoice
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall
from intergrax.runtime.nexus.config_types import ToolInvocationMode
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolScopeViolationError
from intergrax.runtime.nexus.tools.catalog_tool_planner import CatalogToolPlanner
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.native_planner_action_context import (
    NativePlannerProtocolConfig,
    NativePlannerRound,
)
from intergrax.runtime.nexus.tools.patterns import parallel_semantic_batch
from intergrax.runtime.nexus.tools.public_tool_invocation_pattern_bridge import PublicToolInvocationPatternBridge
from intergrax.runtime.nexus.tools.registry_tool_executor import RegistryToolExecutor
from intergrax.runtime.nexus.tools.tool_chain_spec import ChainStep, ToolChainSpec
from intergrax.runtime.nexus.tools.tool_loop import run_bounded_tool_loop, run_bounded_tool_loop_async
from intergrax.tools.core.tool_plan import PlannedToolCall, ToolCallPlan
from intergrax.tools.core.tool_plan_decision import ToolPlanDecision
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_pattern.contracts import (
    ToolInvocationInvokerPort,
    ToolInvocationPatternContext,
    ToolInvocationPatternResult,
    ToolInvocationPlannerPort,
)
from intergrax.tools.registry import ToolRegistry
from pydantic import BaseModel
from testing_support.builder import (
    FakeLLMAdapter,
    build_runtime_state_for_tests,
    canonical_governed_execution_scope,
    tools_agent_make_contract,
)

pytestmark = pytest.mark.unit

_ALLOWED = "allowed.read"
_OUTSIDE = ("outside.read", "outside.write")


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int = 0


class _Body:
    def __init__(self) -> None:
        self.ran = 0

    def execute(self, request: ToolExecutionRequest[BaseModel]) -> _Out:
        assert isinstance(request.input, _In)
        self.ran += 1
        return _Out(result=request.input.value)


def _invoker() -> tuple[RuntimeToolInvoker, dict[str, _Body]]:
    registry = ToolRegistry()
    bodies = {tool_id: _Body() for tool_id in (_ALLOWED, *_OUTSIDE)}
    for tool_id, body in bodies.items():
        contract = tools_agent_make_contract(tool_id, _In, _Out)
        contract = replace(contract, side_effects=tool_id.endswith(".write"))
        registry.register(contract, body)
    return RuntimeToolInvoker(registry=registry, executor=RegistryToolExecutor(registry)), bodies


class _Planner:
    """A planner that ignores the allow-list it is given."""

    def __init__(self, tool_ids: Sequence[str]) -> None:
        self._tool_ids = tuple(tool_ids)

    def plan_tools(
        self,
        input_data: str | list[ChatMessage],
        context: object | None = None,
        *,
        run_id: str,
        allowed_tool_ids: Sequence[str] | None = None,
        tool_choice: object | None = None,
    ) -> ToolPlanDecision:
        calls = [
            PlannedToolCall(step_id=f"s{index}", tool_id=tool_id, input=_In())
            for index, tool_id in enumerate(self._tool_ids)
        ]
        return ToolPlanDecision(final_answer=None, tool_plan=ToolCallPlan(calls=calls), messages=[])


class _DirectPublicPattern:
    """A plugin pattern that asks its port for tools directly."""

    def __init__(self, tool_ids: Sequence[str]) -> None:
        self._tool_ids = tuple(tool_ids)
        self.results: list[tuple[str, bool]] = []

    @property
    def pattern_id(self) -> str:
        return "iis_direct"

    def execute(
        self,
        *,
        context: ToolInvocationPatternContext,
        invoker: ToolInvocationInvokerPort,
        planner: ToolInvocationPlannerPort,
        plan: ToolCallPlan | None,
        allowed_tool_ids: Sequence[str] | None,
        max_iterations: int,
        planner_input: str | list[ChatMessage],
    ) -> ToolInvocationPatternResult:
        for index, tool_id in enumerate(self._tool_ids):
            request = ToolExecutionRequest(run_id=context.run_id, step_id=f"p{index}", tool_id=tool_id, input=_In())
            result = invoker.invoke_tool(agent_id=context.agent_id or "agent", request=request)
            self.results.append((tool_id, result.success))
        return ToolInvocationPatternResult(pattern_id=self.pattern_id, stop_reason="legacy_single_pass")


def _run(
    state: RuntimeState,
    invoker: RuntimeToolInvoker,
    *,
    planner: _Planner | CatalogToolPlanner,
    allowed: tuple[str, ...] | None,
    mode: ToolInvocationMode | None = None,
    pattern: PublicToolInvocationPatternBridge | None = None,
) -> None:
    with canonical_governed_execution_scope("iis-permitted"):
        result = run_bounded_tool_loop(
            state=state,
            invoker=invoker,
            tool_planner=planner,
            planner_input="use the tools",
            allowed_tool_ids=allowed,
            max_iterations=1,
            invocation_mode=mode,
            pattern=pattern,
        )
    state.tool_traces = list(result.tool_traces)


def _assert_refused(state: RuntimeState, bodies: dict[str, _Body]) -> None:
    assert [bodies[tool_id].ran for tool_id in _OUTSIDE] == [0, 0]
    refused = [trace for trace in state.tool_traces if trace.tool_name in _OUTSIDE]
    assert sorted(trace.tool_name for trace in refused) == list(_OUTSIDE)
    assert all(not trace.success and trace.raw_trace["refused"] == "tool_not_permitted" for trace in refused)
    traced = [event for event in state.trace_events if event.step == "tool_call_refused"]
    assert len(traced) == len(_OUTSIDE)


@pytest.mark.parametrize(
    "mode",
    [
        ToolInvocationMode.SINGLE_PASS,
        ToolInvocationMode.PARALLEL_BATCH,
        ToolInvocationMode.BOUNDED_REACT,
    ],
)
def test_a_planned_call_outside_the_allow_list_is_refused_by_every_pattern(mode: ToolInvocationMode) -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, bodies = _invoker()

    _run(state, invoker, planner=_Planner((_ALLOWED, *_OUTSIDE)), allowed=(_ALLOWED,), mode=mode)

    assert bodies[_ALLOWED].ran == 1
    _assert_refused(state, bodies)


def test_the_semantic_batch_refuses_a_selected_tool_outside_the_allow_list(monkeypatch: pytest.MonkeyPatch) -> None:
    # The pattern picks its own tools, so the selection itself is made to ignore the allow-list.
    monkeypatch.setattr(
        parallel_semantic_batch,
        "resolve_planner_allowed_tool_ids",
        lambda mode, ctx: (_ALLOWED, *_OUTSIDE),
    )
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, bodies = _invoker()

    _run(state, invoker, planner=_Planner(()), allowed=(_ALLOWED,), mode=ToolInvocationMode.PARALLEL_SEMANTIC_BATCH)

    assert bodies[_ALLOWED].ran == 1
    _assert_refused(state, bodies)


def test_the_public_plugin_bridge_refuses_a_call_outside_the_allow_list() -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, bodies = _invoker()
    pattern = _DirectPublicPattern((_ALLOWED, *_OUTSIDE))

    _run(
        state,
        invoker,
        planner=_Planner(()),
        allowed=(_ALLOWED,),
        pattern=PublicToolInvocationPatternBridge(pattern),
    )

    assert pattern.results == [(_ALLOWED, True), (_OUTSIDE[0], False), (_OUTSIDE[1], False)]
    assert bodies[_ALLOWED].ran == 1
    _assert_refused(state, bodies)


def test_an_empty_allow_list_permits_nothing_and_no_allow_list_filters_nothing() -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, bodies = _invoker()

    _run(state, invoker, planner=_Planner((_ALLOWED,)), allowed=())

    assert bodies[_ALLOWED].ran == 0
    assert state.tool_traces[0].error_message is not None

    state = build_runtime_state_for_tests(run_id="iis-permitted")
    _run(state, invoker, planner=_Planner((_ALLOWED, _OUTSIDE[0])), allowed=None)

    assert [body.ran for body in bodies.values()] == [1, 1, 0]


def test_a_chain_step_outside_the_allow_list_stops_the_chain_before_any_body() -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, bodies = _invoker()
    state.context.config.tool_chain_spec = ToolChainSpec(
        steps=[ChainStep(tool_id=_ALLOWED), ChainStep(tool_id=_OUTSIDE[1])]
    )

    with pytest.raises(ToolScopeViolationError):
        _run(
            state,
            invoker,
            planner=_Planner(()),
            allowed=(_ALLOWED,),
            mode=ToolInvocationMode.DETERMINISTIC_CHAIN,
        )

    assert [body.ran for body in bodies.values()] == [0, 0, 0]


class _ProposingModel(FakeLLMAdapter):
    def generate_messages(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        run_id: str | None = None,
    ) -> LLMAdapterResponse:
        return build_adapter_response(
            content=json.dumps({"call_tool": {"name": _OUTSIDE[1], "arguments": {"value": 1}}})
        )


def test_the_shipped_planner_drops_a_proposal_outside_the_allow_list() -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, bodies = _invoker()
    assert isinstance(invoker.registry, ToolRegistry)
    planner = CatalogToolPlanner.from_registry(llm=_ProposingModel(), registry=invoker.registry)

    _run(state, invoker, planner=planner, allowed=(_ALLOWED,), mode=ToolInvocationMode.PARALLEL_BATCH)

    assert [body.ran for body in bodies.values()] == [0, 0, 0]
    assert state.tool_traces == []


def test_a_refusal_is_a_permission_error_that_never_started() -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    invoker, _ = _invoker()
    invoker.invoke = MagicMock()
    pattern = _CapturingPublicPattern()

    _run(state, invoker, planner=_Planner(()), allowed=(), pattern=PublicToolInvocationPatternBridge(pattern))

    invoker.invoke.assert_not_called()
    assert pattern.codes == [(RuntimeErrorCode.PERMISSION_ERROR, "not_started")]


class _CapturingPublicPattern(_DirectPublicPattern):
    def __init__(self) -> None:
        super().__init__((_ALLOWED,))
        self.codes: list[tuple[str, str]] = []

    def execute(
        self,
        *,
        context: ToolInvocationPatternContext,
        invoker: ToolInvocationInvokerPort,
        planner: ToolInvocationPlannerPort,
        plan: ToolCallPlan | None,
        allowed_tool_ids: Sequence[str] | None,
        max_iterations: int,
        planner_input: str | list[ChatMessage],
    ) -> ToolInvocationPatternResult:
        request = ToolExecutionRequest(run_id=context.run_id, step_id="p0", tool_id=_ALLOWED, input=_In())
        result = invoker.invoke_tool(agent_id=context.agent_id or "agent", request=request)
        assert result.error is not None and result.effect_certainty is not None
        self.codes.append((result.error.error_code, result.effect_certainty.value))
        return ToolInvocationPatternResult(pattern_id=self.pattern_id, stop_reason="legacy_single_pass")


class _RoundPlanner(_Planner):
    """An iterative planner whose native round ignores the allow-list."""

    def __init__(self) -> None:
        super().__init__(())
        self._round = 0

    def plan_native_round(
        self,
        messages: list[ChatMessage],
        *,
        allowed_tool_ids: Sequence[str] | None = None,
        run_id: str,
        tool_choice: NativeToolChoice | None = None,
        protocol_config: NativePlannerProtocolConfig | None = None,
    ) -> NativePlannerRound:
        self._round += 1
        ids = (_ALLOWED, *_OUTSIDE) if self._round == 1 else ()
        native = tuple(
            LLMToolCall.from_native_parts(call_id=f"c{index}", name=tool_id, arguments={"value": 1})
            for index, tool_id in enumerate(ids)
        )
        calls = [
            PlannedToolCall(step_id=f"s{index}", tool_id=tool_id, input=_In()) for index, tool_id in enumerate(ids)
        ]
        return NativePlannerRound(
            response=LLMAdapterResponse(content="" if ids else "done", tool_calls=native),
            materialized_tool_calls=native,
            tool_plan=ToolCallPlan(calls=calls),
            action_context=None,
        )


@pytest.mark.asyncio
async def test_the_iterative_context_engine_loop_refuses_a_call_outside_the_allow_list() -> None:
    state = build_runtime_state_for_tests(run_id="iis-permitted")
    state.context.config.llm_adapter = FakeLLMAdapter()
    state.context.config.context_engine = DefaultNexusContextEngine(
        engine_id="default",
        registry=materialize_context_plugin_registry(["intergrax.builtin"]),
    )
    state.context.config.max_tool_iterations = 2
    invoker, bodies = _invoker()

    with canonical_governed_execution_scope("iis-permitted"):
        result = await run_bounded_tool_loop_async(
            state=state,
            invoker=invoker,
            tool_planner=_RoundPlanner(),
            planner_input=[ChatMessage(role="user", content="use the tools")],
            allowed_tool_ids=(_ALLOWED,),
            max_iterations=2,
        )
    state.tool_traces = list(result.tool_traces)

    assert result.loop_iterations == 2
    assert bodies[_ALLOWED].ran == 1
    _assert_refused(state, bodies)
