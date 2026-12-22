# © Artur Czarnecki. All rights reserved.

from pathlib import Path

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
from testing_support.host_fixture_wiring import install_diagnostic_cursor_secret, install_host_llm_stub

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
def test_legal_factory_exposes_interaction_intake_route(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Operator-required settings of the strict legal host, with explicit test values.
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    for name, value in (
        ("INTERGRAX_EMBEDDING_PROVIDER", "ollama"),
        ("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox")),
        ("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", "log"),
        ("INTERGRAX_INBOUND_VERIFIER", "slack"),
        ("INTERGRAX_SLACK_SIGNING_SECRET", "synthetic-test-secret"),
        ("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true"),
        ("LEGAL_HOST_TENANT_ID", "legal-test-tenant"),
        ("LEGAL_RUNTIME_EVENTS_DB_PATH", str(tmp_path / "runtime_events.db")),
        ("LEGAL_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4317"),
        ("LEGAL_ENABLE_RAG", "true"),
        ("LEGAL_ENABLE_WEBSEARCH", "true"),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LEGAL_INCLUDE_MCP", "false")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_HARNESS_API_KEY", "gate-test-harness-key")
    from legal_application.host.main import create_legal_process_app
    from legal_application.host.settings import LegalBackendSettings
    from legal_application.tests.legal_reference_lifecycle import activated_legal_composition

    settings = LegalBackendSettings.from_env()
    with activated_legal_composition(settings, tmp_path) as (composition, _):
        app = create_legal_process_app(process_composition=composition, settings=settings)
        paths = set(app.openapi()["paths"])
    assert "/v1/interactions/intake" in paths
