# © Artur Czarnecki. All rights reserved.

from typing import Any

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionStatus
from intergrax.contracts.tool_request import ToolRequest, ToolResponseStatus
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.tools.tool_gateway import RuntimeToolGateway
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import build_runtime_state_for_tests
from testing_support.graph_execution_context import bound_graph_execution_context

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.no_ci]


@pytest.mark.unit
@pytest.mark.gate
@pytest.mark.asyncio
async def test_tool_gateway_before_tool_call_hook_blocks() -> None:
    pipeline = MiddlewarePipeline()

    async def block_tool(_ctx: HookContext) -> HookResult:
        return HookResult(action=HookAction.BLOCK, reason="tool denied")

    pipeline.hooks.register(HookPoint.BEFORE_TOOL_CALL, block_tool)

    state = build_runtime_state_for_tests(run_id="tool-hook-run")
    gateway = RuntimeToolGateway.for_state(state, middleware=pipeline)
    response = await gateway.invoke(
        ToolRequest(
            request_id="r1",
            tool_name="rag",
            agent_id="echo",
            step_id="s1",
            input={},
        ),
    )
    assert response.status == ToolResponseStatus.DENIED
    assert "tool denied" in (response.error or "")


@pytest.mark.unit
@pytest.mark.gate
@pytest.mark.asyncio
async def test_graph_executor_agent_selection_hook_blocks() -> None:
    pipeline = MiddlewarePipeline()

    async def block_selection(_ctx: HookContext) -> HookResult:
        return HookResult(action=HookAction.BLOCK, reason="selection denied")

    pipeline.hooks.register(HookPoint.BEFORE_AGENT_SELECTION, block_selection)

    registry = AgentRegistry()
    registry.register(EchoAgent())
    executor = GraphExecutor(registry, middleware=pipeline)

    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="hi",
        context=TaskContext(capability="echo.basic"),
    )
    plan = NexusPlan(
        plan_id="p1",
        task_id=task.task_id,
        classification="single_agent",
        steps=[
            PlanStep(step_id="s1", agent_id="echo", capability="echo.basic"),
        ],
    )
    graph = plan_to_execution_graph(plan)

    with bound_graph_execution_context():
        executions, _retries, _graph, success = await executor.execute(graph, task)
    assert success is False
    assert [(item.status, item.errors) for item in executions] == [
        (AgentExecutionStatus.FAILED, ["selection denied"]),
    ]


@pytest.mark.unit
@pytest.mark.gate
def test_legal_factory_exposes_interaction_intake_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEGAL_INCLUDE_MCP", "false")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "gate-test-harness-key")
    from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
    from intergrax.applications.contracts.application_host import ApplicationProfile
    from intergrax.applications.contracts.execution_mode import ExecutionMode
    from intergrax.fastapi_core.config import ApiEnvironment
    from testing_support.host_fixture_wiring import (
        install_diagnostic_cursor_secret,
        install_host_llm_stub,
        reference_host_document_store,
    )

    from legal_application.host.factory import create_legal_backend_app
    from legal_application.host.settings import LegalBackendSettings
    from legal_application.tests.legal_ac3_projection import (
        build_legal_host_test_manifest,
        build_legal_test_registry_projection,
    )

    settings = LegalBackendSettings(
        environment=ApiEnvironment.DEV,
        legal_product_profile="strict_legal",
        legal_llm_provider="ollama",
        legal_default_agent_id="legal",
        route_prefix="/v1/legal",
        identity_source="body_or_context",
        cors_allow_origins=frozenset(),
        allowed_hosts=frozenset(),
        openapi_enabled_override=True,
        session_sqlite_path=None,
        api_keys_map={},
        enable_rag=True,
        enable_websearch=True,
    )
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    # The shipped STRICT Legal host needs operator infrastructure (OTLP endpoint, host tenant); compose it relaxed.
    manifest = build_legal_host_test_manifest(settings)
    meta = manifest.environment.meta.model_copy(
        update={"execution_mode": ExecutionMode.BALANCED, "application_profile": ApplicationProfile.LAB}
    )
    relaxed = manifest.model_copy(update={"environment": manifest.environment.model_copy(update={"meta": meta})})
    monkeypatch.setattr("legal_application.host.factory.build_legal_manifest", lambda _settings=None: relaxed)
    monkeypatch.setattr(
        "legal_application.tests.legal_ac3_projection.build_legal_environment_profile",
        lambda _settings: relaxed.environment,
    )

    def _relaxed_runtime(manifest: Any, env: Any, **kwargs: Any) -> Any:
        kwargs.pop("registry_projection")  # development assembly builds its own registry
        kwargs["tenant_id"] = "tenant-a"  # the shipped factory passes no host tenant
        return build_harness_host_runtime(manifest, env, **kwargs)

    monkeypatch.setattr("legal_application.host.factory.build_harness_host_runtime", _relaxed_runtime)
    app = create_legal_backend_app(
        registry_projection=build_legal_test_registry_projection(settings),
        settings=settings,
        document_store=reference_host_document_store(),
    )
    paths = set(app.openapi()["paths"])  # included routers are not flattened into app.routes
    assert "/v1/interactions/intake" in paths
