# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.contracts.execution_identity import (
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    validate_execution_id,
)
from intergrax.fastapi_core.context import RequestContext, get_request_context
from intergrax.runtime.execution.facade import Execution as ExecutionFacade
from intergrax.runtime.execution.request import ExecutionCapability, ExecutionRequest
from intergrax.runtime.execution.strategy import ExecutionStrategy, StrategyResolver
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.execution.task_adapter import TaskExecutionInput
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.builder import MeteringFakeLLMAdapter
from tests.fixtures.harness_host_task_execution import (
    build_harness_environment_host_task_execution,
)

from governed_contractor_application.host.environment_profile import (
    build_governed_contractor_environment_profile,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.serving.fastapi_router import (
    GovernedContractorRunService,
    GovernedContractorServingConfig,
    mount_governed_contractor_routes,
)

pytestmark = [pytest.mark.unit]

_PREFIX = "/v1/governed_contractor"


def _http_ctx() -> RequestContext:
    return RequestContext(
        request_id="req-canonical",
        path=f"{_PREFIX}/run",
        method="POST",
        tenant_id="tenant-canonical",
        user_id="user-canonical",
        auth=None,
    )


def _build_service(nexus_loop: NexusLoop) -> GovernedContractorRunService:
    env = build_governed_contractor_environment_profile(GovernedContractorBackendSettings.from_env())
    host_execution = build_harness_environment_host_task_execution(nexus_loop, env)
    return GovernedContractorRunService.from_config(
        GovernedContractorServingConfig(
            host_execution=host_execution,
            default_agent_id="external_contractor_adapter",
        )
    )


@pytest.fixture
def _stub_host_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = MeteringFakeLLMAdapter()

    def _resolve(
        env: object,
        agent_override: object | None = None,
        **_: object,
    ) -> object:
        del env
        if agent_override is not None:
            return agent_override
        return adapter

    monkeypatch.setattr(
        "intergrax.applications._shared.llm_resolver.resolve_llm_adapter",
        _resolve,
    )


@pytest.mark.asyncio
async def test_governed_contractor_root_uses_canonical_execution_facade() -> None:
    registry = AgentRegistry()
    nexus_loop = NexusLoop(registry, production_mode=False)
    service = _build_service(nexus_loop)
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="facade proof",
        agent_id="external_contractor_adapter",
        context=TaskContext(capability="external_contractor.adapt"),
    )
    facade_calls = 0
    original_execute = ExecutionFacade.execute

    async def _spy_execute(self, request, *, options, **kwargs):
        nonlocal facade_calls
        facade_calls += 1
        return await original_execute(self, request, options=options, **kwargs)

    with patch.object(ExecutionFacade, "execute", _spy_execute):
        with patch(
            "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
            new_callable=AsyncMock,
            return_value=TaskResult(
                task_id=task.task_id,
                run_id=mint_run_id(),
                state=TaskState.COMPLETED,
                answer="ok",
                authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            ),
        ):
            from governed_contractor_application.serving.schemas import GovernedContractorRunRequestV1

            await service.run_task(
                GovernedContractorRunRequestV1(
                    message="facade proof",
                    capability="external_contractor.adapt",
                ),
                _http_ctx(),
            )

    assert facade_calls == 1
    factory_source = (Path(__file__).resolve().parents[2] / "host" / "factory.py").read_text(encoding="utf-8")
    assert "runtime.execution" in factory_source
    assert "build_governed_contractor_host_task_execution" not in factory_source
    assert "UnifiedTaskRunner" not in factory_source


def test_governed_contractor_http_root_uses_canonical_execution_facade(
    _stub_host_llm: None,
) -> None:
    # Mounts the product HTTP routes only; production admission has its own strict tests.
    registry = AgentRegistry()
    env = build_governed_contractor_environment_profile(GovernedContractorBackendSettings.from_env())
    app = FastAPI()
    mount_governed_contractor_routes(
        app,
        host_execution=build_harness_environment_host_task_execution(NexusLoop(registry, production_mode=False), env),
        registry=registry,
    )
    app.dependency_overrides[get_request_context] = _http_ctx
    facade_calls = 0
    original_execute = ExecutionFacade.execute

    async def _spy_execute(self, request, *, options, **kwargs):
        nonlocal facade_calls
        facade_calls += 1
        return await original_execute(self, request, options=options, **kwargs)

    with patch.object(ExecutionFacade, "execute", _spy_execute):
        with patch(
            "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
            new_callable=AsyncMock,
            return_value=TaskResult(
                task_id=mint_task_id(),
                run_id=mint_run_id(),
                state=TaskState.COMPLETED,
                answer="ok",
                authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            ),
        ):
            response = TestClient(app).post(
                f"{_PREFIX}/run",
                json={"message": "hello", "capability": "external_contractor.adapt"},
            )

    assert response.status_code == 200
    assert facade_calls == 1


@pytest.mark.asyncio
async def test_governed_contractor_adapt_does_not_root_call_nexus_handle_task() -> None:
    registry = AgentRegistry()
    nexus_loop = NexusLoop(registry, production_mode=False)
    nexus_loop.handle_task = AsyncMock()  # type: ignore[method-assign]
    service = _build_service(nexus_loop)

    with patch(
        "intergrax.runtime.execution.host_task.TaskBoundAgenticDelegate.execute",
        new_callable=AsyncMock,
        return_value=TaskResult(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="ok",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        ),
    ):
        from governed_contractor_application.serving.schemas import GovernedContractorRunRequestV1

        await service.run_task(
            GovernedContractorRunRequestV1(
                message="adapt proof",
                capability="external_contractor.adapt",
            ),
            _http_ctx(),
        )

    nexus_loop.handle_task.assert_not_called()


@pytest.mark.asyncio
async def test_governed_contractor_adapt_reaches_strategy_router_with_agentic_capability() -> None:
    registry = AgentRegistry()
    nexus_loop = NexusLoop(registry, production_mode=False)
    service = _build_service(nexus_loop)
    captured: dict[str, object] = {}

    async def _capture_execute(
        self: StrategyExecutionRouter[TaskExecutionInput, TaskResult, TaskResult],
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        captured["strategy"] = StrategyResolver().resolve(request)
        captured["capabilities"] = request.capabilities
        return TaskResult(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="routed",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch.object(StrategyExecutionRouter, "execute", _capture_execute):
        from governed_contractor_application.serving.schemas import GovernedContractorRunRequestV1

        await service.run_task(
            GovernedContractorRunRequestV1(
                message="strategy proof",
                capability="external_contractor.adapt",
            ),
            _http_ctx(),
        )

    assert captured["strategy"] is ExecutionStrategy.AGENTIC
    assert captured["capabilities"] == frozenset({ExecutionCapability.AGENT})


@pytest.mark.asyncio
async def test_governed_contractor_root_execution_id_is_platform_owned() -> None:
    registry = AgentRegistry()
    nexus_loop = NexusLoop(registry, production_mode=False)
    service = _build_service(nexus_loop)
    caller_execution_id = mint_execution_id()
    observed: dict[str, object] = {}

    async def _capture_execute(
        self: StrategyExecutionRouter[TaskExecutionInput, TaskResult, TaskResult],
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        from intergrax.contracts.execution_identity import require_active_execution_id

        observed["execution_id"] = require_active_execution_id()
        return TaskResult(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="identity",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch.object(StrategyExecutionRouter, "execute", _capture_execute):
        from governed_contractor_application.serving.schemas import GovernedContractorRunRequestV1

        await service.run_task(
            GovernedContractorRunRequestV1(
                message="identity proof",
                capability="external_contractor.adapt",
                metadata={"execution_id": caller_execution_id},
            ),
            _http_ctx(),
        )

    active_execution_id = observed["execution_id"]
    assert isinstance(active_execution_id, str)
    validate_execution_id(active_execution_id)
    assert active_execution_id != caller_execution_id


@pytest.mark.asyncio
async def test_governed_contractor_request_produces_single_root_execution_invocation() -> None:
    registry = AgentRegistry()
    nexus_loop = NexusLoop(registry, production_mode=False)
    service = _build_service(nexus_loop)
    router_calls = 0
    facade_calls = 0
    original_facade_execute = ExecutionFacade.execute

    async def _count_facade_execute(self, request, *, options, **kwargs):
        nonlocal facade_calls
        facade_calls += 1
        return await original_facade_execute(self, request, options=options, **kwargs)

    async def _count_router_execute(
        self: StrategyExecutionRouter[TaskExecutionInput, TaskResult, TaskResult],
        request: ExecutionRequest[TaskExecutionInput, TaskResult],
    ) -> TaskResult:
        nonlocal router_calls
        router_calls += 1
        return TaskResult(
            task_id=mint_task_id(),
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="one",
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch.object(ExecutionFacade, "execute", _count_facade_execute):
        with patch.object(StrategyExecutionRouter, "execute", _count_router_execute):
            from governed_contractor_application.serving.schemas import GovernedContractorRunRequestV1

            await service.run_task(
                GovernedContractorRunRequestV1(
                    message="single root",
                    capability="external_contractor.adapt",
                ),
                _http_ctx(),
            )

    assert facade_calls == 1
    assert router_calls == 1
