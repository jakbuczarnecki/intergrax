# © Artur Czarnecki. All rights reserved.

"""PLG-07: a missing allow-list on a fail-closed posture must not widen tool authority."""

from __future__ import annotations

import pytest
from intergrax.runtime.nexus.tools.tool_access_policy import ToolAccessPolicy
from intergrax.runtime.nexus.tools.tool_runtime import tool_invocation_plan_from_capability_payload

pytestmark = pytest.mark.unit

_DECLARED = "registry.contracted.tool"
_EXTRA = "runtime.self.granted.extra"


def _plan():
    return tool_invocation_plan_from_capability_payload({"tool_ids": [_DECLARED, _EXTRA], "use_tools": True})


def test_none_allowed_tools_fail_closed_refuses_undeclared_tools() -> None:
    bounded = ToolAccessPolicy.apply(_plan(), allowed_tools=None, fail_closed=True)

    assert bounded.tool_ids == ()
    assert bounded.use_tools is False


def test_none_allowed_tools_fail_closed_is_bounded_by_declared_contract() -> None:
    bounded = ToolAccessPolicy.apply(
        _plan(),
        allowed_tools=None,
        fail_closed=True,
        declared_tool_ids=(_DECLARED,),
    )

    assert bounded.tool_ids == (_DECLARED,)


def test_none_allowed_tools_non_fail_closed_keeps_lab_behavior() -> None:
    bounded = ToolAccessPolicy.apply(_plan(), allowed_tools=None)

    assert set(bounded.tool_ids) == {_DECLARED, _EXTRA}
    assert ToolAccessPolicy.is_tool_allowed(_EXTRA, None) is True


def test_is_tool_allowed_none_fail_closed() -> None:
    assert ToolAccessPolicy.is_tool_allowed(_EXTRA, None, fail_closed=True) is False
    assert ToolAccessPolicy.is_tool_allowed(_DECLARED, None, fail_closed=True, declared_tool_ids=(_DECLARED,)) is True


def _runtime_state(*, fail_closed: bool):
    from unittest.mock import MagicMock

    from intergrax.runtime.nexus.config import RuntimeConfig
    from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
    from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
    from intergrax.runtime.nexus.session.chat_session import ChatSession
    from testing_support.builder import (
        FakeLLMAdapter,
        build_in_memory_session_manager,
        build_runtime_request_for_tests,
        canonical_run_id_for_tests,
    )

    run_id = canonical_run_id_for_tests("plg07-e2e")
    config = RuntimeConfig(
        llm_adapter=FakeLLMAdapter(),
        production_mode=False,
        enable_rag=True,
        tool_access_fail_closed=fail_closed,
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
        seed="plg07", tenant_id="t1", agent_id="a1", user_id="u1", session_id="s1"
    )
    return RuntimeState(
        context=ctx,
        request=request,
        run_id=run_id,
        session=ChatSession(id="s1", tenant_id="t1", user_id="u1"),
        tool_traces=[],
    )


@pytest.mark.parametrize(("fail_closed", "rag_runs"), [(True, False), (False, True)], ids=["fail-closed", "lab"])
@pytest.mark.asyncio
async def test_tool_runtime_none_allowed_tools_end_to_end(fail_closed: bool, rag_runs: bool) -> None:
    from unittest.mock import AsyncMock, patch

    from intergrax.runtime.nexus.tools.tool_runtime import ToolInvocationPlan, ToolRuntime
    from intergrax.tools.unified.constants import RAG_RETRIEVE_TOOL_ID
    from testing_support.builder import canonical_execution_identity_scope

    state = _runtime_state(fail_closed=fail_closed)
    plan = ToolInvocationPlan.from_tool_ids([RAG_RETRIEVE_TOOL_ID])

    with (
        patch("intergrax.runtime.nexus.tools.plan_context_invocation.run_rag_context", new=AsyncMock()) as rag,
        canonical_execution_identity_scope(state.run_id),
    ):
        await ToolRuntime.invoke(state=state, plan=plan, allowed_tools=None)

    assert (rag.await_count == 1) is rag_runs


def test_product_posture_materialized_config_is_tool_access_fail_closed() -> None:
    from intergrax.agents.reference_harness import default_reference_harness
    from intergrax.applications._shared.lab_environment_profile import build_lab_environment_profile
    from intergrax.applications._shared.runtime_config_bridge import materialize_runtime_config
    from intergrax.applications.contracts.application_host import ApplicationProfile
    from testing_support.builder import FakeLLMAdapter, build_runtime_request_for_tests

    from lab_application.host.settings import LabApplicationSettings

    env = build_lab_environment_profile(LabApplicationSettings.from_env())
    env = env.model_copy(update={"context_profile": env.context_profile.model_copy(update={"enable_rag": False})})
    request = build_runtime_request_for_tests(
        seed="plg07b", tenant_id="t1", agent_id="echo", user_id="u1", session_id="s1"
    )
    lab = materialize_runtime_config(request, default_reference_harness(), env, llm_adapter=FakeLLMAdapter())
    product_env = env.model_copy(
        update={"meta": env.meta.model_copy(update={"application_profile": ApplicationProfile.PRODUCT})}
    )
    product = materialize_runtime_config(
        request, default_reference_harness(), product_env, llm_adapter=FakeLLMAdapter()
    )

    assert product.tool_access_fail_closed is True
    assert lab.tool_access_fail_closed is False
