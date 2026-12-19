# © Artur Czarnecki. All rights reserved.

"""PLG-07 through the gateway entry points: no allow-list on a fail-closed posture denies the tool."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.tool_request import ToolRequest, ToolResponseStatus
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.session.chat_session import ChatSession
from intergrax.runtime.nexus.tools.tool_gateway import RuntimeToolGateway
from intergrax.runtime.nexus.tools.tool_runtime import ToolRuntime
from intergrax.runtime.nexus.tools.uaep_tool_gateway import BoundToolGateway
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_runtime_request_for_tests,
    canonical_run_id_for_tests,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_TOOL = "registry.contracted.tool"


def _state(*, fail_closed: bool, declared: tuple[str, ...] | None = None) -> RuntimeState:
    config = RuntimeConfig(
        llm_adapter=FakeLLMAdapter(),
        production_mode=False,
        enable_rag=False,
        tool_access_fail_closed=fail_closed,
        declared_tool_ids=declared,
    )
    ctx = RuntimeContext(
        config=config,
        session_manager=build_in_memory_session_manager(),
        prompt_registry=MagicMock(),
        context_builder=MagicMock(),
        rag_prompt_builder=MagicMock(),
        websearch_executor=MagicMock(),
        websearch_prompt_builder=MagicMock(),
    )
    request = build_runtime_request_for_tests(
        seed="plg07gw", tenant_id="t1", agent_id="a1", user_id="u1", session_id="s1"
    )
    return RuntimeState(
        context=ctx,
        request=request,
        run_id=canonical_run_id_for_tests("plg07-gw"),
        session=ChatSession(id="s1", tenant_id="t1", user_id="u1"),
        tool_traces=[],
    )


def _request() -> ToolRequest:
    return ToolRequest(tool_name=_TOOL, agent_id="a1", step_id="s1", input={})


async def test_gateway_denies_undeclared_tool_without_allow_list_when_fail_closed() -> None:
    gateway = RuntimeToolGateway.for_state(_state(fail_closed=True), allowed_tools=None)

    response = await gateway.invoke(_request())

    assert response.status is ToolResponseStatus.DENIED
    assert response.error == f"tool_not_allowed:{_TOOL}"


async def test_gateway_admits_declared_tool_when_fail_closed() -> None:
    gateway = RuntimeToolGateway.for_state(_state(fail_closed=True, declared=(_TOOL,)), allowed_tools=None)

    response = await gateway.invoke(_request())

    # Past the access policy: the tool is not in any registry, so dispatch fails rather than denies.
    assert response.status is ToolResponseStatus.FAILED
    assert response.error == f"unknown_capability_tool:{_TOOL}"


async def test_gateway_lab_posture_without_allow_list_is_not_denied() -> None:
    gateway = RuntimeToolGateway.for_state(_state(fail_closed=False), allowed_tools=None)

    response = await gateway.invoke(_request())

    assert response.status is ToolResponseStatus.FAILED


async def test_tool_runtime_invoke_request_denies_when_fail_closed() -> None:
    response = await ToolRuntime.invoke_request(state=_state(fail_closed=True), request=_request())

    assert response.status is ToolResponseStatus.DENIED


async def test_uaep_bound_gateway_default_allow_list_denies_when_fail_closed() -> None:
    state = _state(fail_closed=True)
    exec_ctx = RuntimeExecutionContext(
        task_id=state.request.task_id,
        run_id=state.run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        agent_id="a1",
        metadata={"runtime_state": state},
    )

    response = await BoundToolGateway(exec_ctx).invoke(_request())

    assert response.status is ToolResponseStatus.DENIED
    assert response.error == f"tool_not_allowed:{_TOOL}"
