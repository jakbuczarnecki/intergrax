# © Artur Czarnecki. All rights reserved.

from typing import Protocol, runtime_checkable

import pytest
from intergrax.applications._shared.task_control_wiring import (
    build_reliability_task_enricher,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.autonomy_level import AutonomyLevel
from intergrax.contracts.execution_identity import mint_task_id
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner

from poc_template_application.host.factory import create_poc_template_application
from poc_template_application.host.settings import PocTemplateApplicationSettings

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]


@runtime_checkable
class _IncludedRoute(Protocol):
    include_context: object
    original_router: object


def _mounted_paths(routes, prefix: str = "") -> set[str]:  # type: ignore[no-untyped-def]
    """Collect route paths; FastAPI includes routers lazily (``_IncludedRouter`` has no ``path``)."""
    paths: set[str] = set()
    for route in routes:
        if isinstance(route, _IncludedRoute) and route.include_context is not None:
            paths |= _mounted_paths(
                route.original_router.routes,  # type: ignore[attr-defined]
                prefix + (route.include_context.prefix or ""),  # type: ignore[attr-defined]
            )
        else:
            paths.add(prefix + route.path)
    return paths


def test_build_reliability_task_enricher_applies_defaults() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults()
    env.reliability_profile.default_autonomy_level = AutonomyLevel.ASK
    enricher = build_reliability_task_enricher(env)
    task = enricher(
        Task(
            task_id=mint_task_id(),
            tenant_id="t",
            user_id="u",
            message="m",
            context=TaskContext(capability="echo.basic"),
        )
    )
    assert task.options.governance.autonomy_level is AutonomyLevel.ASK


def test_poc_template_mounts_harness_task_routes_by_default() -> None:
    settings = PocTemplateApplicationSettings(
        include_task_control=True,
        include_mcp=False,
        include_scheduler=False,
        include_interaction_routes=False,
    )
    app = create_poc_template_application(settings=settings)
    paths = _mounted_paths(app.routes)
    assert "/v1/tasks/run-async" in paths
    assert "/v1/tasks/{task_id}/cancel" in paths


@pytest.mark.asyncio
async def test_unified_task_runner_applies_enricher() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults()
    env.reliability_profile.default_autonomy_level = AutonomyLevel.MANUAL

    class _StubExecutionPort:
        async def execute(  # type: ignore[no-untyped-def]
            self,
            task: Task,
            *,
            run_id,
            attempt_id=None,
            resume_checkpoint=None,
            execution_id=None,
            restore_existing_execution=False,
        ):
            from intergrax.runtime.task.task import TaskResult, TaskState

            assert task.options.governance.autonomy_level is AutonomyLevel.MANUAL
            return TaskResult(
                authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
                task_id=task.task_id,
                state=TaskState.COMPLETED,
                answer="ok",
            )

    enricher = build_reliability_task_enricher(env)
    runner = UnifiedTaskRunner(_StubExecutionPort(), task_enricher=enricher)

    await runner.run_task(
        Task(
            task_id=mint_task_id(),
            tenant_id="t",
            user_id="u",
            message="m",
        )
    )
