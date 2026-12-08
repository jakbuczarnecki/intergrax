# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.contracts.execution_identity import require_active_execution_identity
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.hooks.hook_context import HookAction, HookContext, HookResult
from intergrax.runtime.hooks.hook_point import HookPoint
from intergrax.runtime.hooks.parity import HookCoverage, hook_coverage, list_hook_points_by_coverage
from intergrax.runtime.middleware.pipeline import MiddlewarePipeline
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from testing_support.graph_execution_context import bound_graph_execution_context

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


async def _handle_with_identity(loop: NexusLoop, task: Task) -> TaskResult:
    with bound_graph_execution_context():
        run_id, attempt_id = require_active_execution_identity()
        token = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(
                tenant_id=task.tenant_id,
                workspace_id="w1",
                principal_id=task.user_id,
            ),
        )
        try:
            return await loop.handle_task(task, run_id=run_id, attempt_id=attempt_id)
        finally:
            reset_active_execution_governance_identity(token)


@pytest.mark.gate
def test_hook_parity_documents_wired_lifecycle_points() -> None:
    wired = set(list_hook_points_by_coverage(HookCoverage.WIRED))
    assert HookPoint.BEFORE_TASK_INTAKE in wired
    assert HookPoint.AFTER_PLANNING in wired
    assert HookPoint.BEFORE_HUMAN_APPROVAL in wired
    assert HookPoint.BEFORE_STEP in wired
    assert hook_coverage(HookPoint.BEFORE_TOOL_CALL) == HookCoverage.WIRED
    assert hook_coverage(HookPoint.BEFORE_AGENT_SELECTION) == HookCoverage.WIRED


@pytest.mark.asyncio
@pytest.mark.gate
async def test_nexus_loop_lifecycle_hook_blocks_before_planning() -> None:
    observed: list[str] = []

    async def before_planning(_ctx: HookContext) -> HookResult:
        observed.append("before_planning")
        return HookResult(action=HookAction.BLOCK, reason="planning denied")

    pipeline = MiddlewarePipeline()
    pipeline.hooks.register(HookPoint.BEFORE_PLANNING, before_planning)

    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, middleware=pipeline, production_mode=False)

    result = await _handle_with_identity(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="hello",
            context=TaskContext(capability="echo.basic"),
        ),
    )

    assert observed == ["before_planning"]
    assert result.state == TaskState.FAILED
    assert any("planning denied" in err for err in result.summary.validation.errors)


@pytest.mark.asyncio
@pytest.mark.gate
async def test_nexus_loop_emits_intake_and_classification_hooks() -> None:
    observed: list[HookPoint] = []

    def make_handler(point: HookPoint):
        async def _handler(_ctx: HookContext) -> HookResult:
            observed.append(point)
            return HookResult()

        return _handler

    pipeline = MiddlewarePipeline()
    for point in (
        HookPoint.BEFORE_TASK_INTAKE,
        HookPoint.AFTER_TASK_INTAKE,
        HookPoint.BEFORE_CLASSIFICATION,
        HookPoint.AFTER_CLASSIFICATION,
        HookPoint.BEFORE_PLANNING,
        HookPoint.AFTER_PLANNING,
        HookPoint.BEFORE_FINALIZATION,
        HookPoint.AFTER_FINALIZATION,
    ):
        pipeline.hooks.register(point, make_handler(point))

    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, middleware=pipeline, production_mode=False)

    result = await _handle_with_identity(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="hello",
            context=TaskContext(capability="echo.basic"),
        ),
    )

    assert result.state == TaskState.COMPLETED
    assert observed[:6] == [
        HookPoint.BEFORE_TASK_INTAKE,
        HookPoint.AFTER_TASK_INTAKE,
        HookPoint.BEFORE_CLASSIFICATION,
        HookPoint.AFTER_CLASSIFICATION,
        HookPoint.BEFORE_PLANNING,
        HookPoint.AFTER_PLANNING,
    ]
    assert HookPoint.BEFORE_FINALIZATION in observed
    assert HookPoint.AFTER_FINALIZATION in observed
