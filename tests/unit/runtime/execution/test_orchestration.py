# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    require_active_execution_id,
    require_active_execution_identity,
    reset_active_execution_identity,
    validate_execution_id,
)
from intergrax.runtime.execution.harness_task_execution_port import (
    build_harness_root_task_execution_port,
)
from intergrax.runtime.execution.orchestration import (
    OrchestrationExecutor,
    TaskBoundOrchestrationDelegate,
    execute_root_task,
    resolve_root_task_identity,
)
from intergrax.runtime.execution.request import ExecutionCapability, ExecutionRequest
from intergrax.runtime.execution.strategy import ExecutionStrategy, StrategyResolver
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.execution.task_adapter import (
    TaskExecutionInput,
    execution_request_from_task,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from testing_support.nexus_handle_task_impl_stubs import with_runtime_event_metric_scope

if TYPE_CHECKING:
    from intergrax.runtime.long_running.models import TaskCheckpoint

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_orchestration_executor_invokes_handle_task_once_with_active_identity() -> None:
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="hello",
        context=TaskContext(),
    )
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    execution_id = mint_execution_id()
    expected = TaskResult(
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        task_id=task.task_id,
        run_id=run_id,
        state=TaskState.COMPLETED,
    )
    nexus_loop = MagicMock()
    nexus_loop.handle_task = AsyncMock(return_value=expected)

    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
    )
    try:
        result = await OrchestrationExecutor(nexus_loop).execute(task)  # type: ignore[arg-type]
    finally:
        reset_active_execution_identity(token)

    nexus_loop.handle_task.assert_awaited_once_with(
        task,
        run_id=run_id,
        attempt_id=attempt_id,
    )
    assert result is expected


@pytest.mark.asyncio
async def test_orchestration_router_resolves_orchestration_request_with_real_resolver() -> None:
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="hello",
        context=TaskContext(capability="echo.basic", intent="run"),
    )
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    execution_id = mint_execution_id()
    expected = TaskResult(
        authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        task_id=task.task_id,
        run_id=run_id,
        state=TaskState.COMPLETED,
    )
    nexus_loop = MagicMock()
    nexus_loop.handle_task = AsyncMock(return_value=expected)
    request = execution_request_from_task(
        task,
        capabilities=frozenset({ExecutionCapability.ORCHESTRATION}),
        output_type=TaskResult,
    )

    assert StrategyResolver().resolve(request) is ExecutionStrategy.ORCHESTRATION

    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
    )
    try:
        router = StrategyExecutionRouter[
            TaskExecutionInput,
            TaskResult,
            TaskResult,
        ](
            orchestration_executor=TaskBoundOrchestrationDelegate(
                task,
                OrchestrationExecutor(nexus_loop),
            ),
        )
        result = await router.execute(request)
    finally:
        reset_active_execution_identity(token)

    nexus_loop.handle_task.assert_awaited_once_with(
        task,
        run_id=run_id,
        attempt_id=attempt_id,
    )
    assert result is expected


@pytest.mark.asyncio
async def test_orchestration_router_fails_closed_when_strategy_is_not_orchestration() -> None:
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-1",
        user_id="user-1",
        message="hello",
        context=TaskContext(),
    )
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    execution_id = mint_execution_id()
    nexus_loop = MagicMock()
    nexus_loop.handle_task = AsyncMock()
    request = ExecutionRequest(
        input=TaskExecutionInput(message=task.message),
        capabilities=frozenset({ExecutionCapability.TOOLS}),
        output_type=TaskResult,
    )
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
    )
    try:
        router = StrategyExecutionRouter[
            TaskExecutionInput,
            TaskResult,
            TaskResult,
        ](
            orchestration_executor=TaskBoundOrchestrationDelegate(
                task,
                OrchestrationExecutor(nexus_loop),
            ),
        )
        with pytest.raises(RuntimeError, match="AGENTIC strategy is not configured"):
            await router.execute(request)
    finally:
        reset_active_execution_identity(token)

    nexus_loop.handle_task.assert_not_awaited()


@pytest.mark.asyncio
async def test_nexus_preserves_boundary_execution_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    captured: dict[str, RunId | AttemptId | ExecutionId] = {}

    async def _fake_impl(task: Task) -> TaskResult:
        active_run_id, active_attempt_id = require_active_execution_identity()
        captured["run_id"] = active_run_id
        captured["attempt_id"] = active_attempt_id
        captured["execution_id"] = require_active_execution_id()
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=active_run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="execute")
    identity = resolve_root_task_identity(run_id=run_id, attempt_id=attempt_id)
    await execute_root_task(task, nexus_loop=loop, identity=identity)

    assert captured["run_id"] == run_id
    assert captured["attempt_id"] == attempt_id
    assert captured["execution_id"] == identity.execution_id


@pytest.mark.asyncio
async def test_nexus_does_not_rebind_when_boundary_execution_id_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.runtime.execution import boundary as boundary_module

    bind_calls: list[tuple[RunId, AttemptId]] = []
    original_bind = boundary_module.bind_active_execution_identity

    def _spy_bind(
        *,
        run_id: RunId,
        attempt_id: AttemptId,
        execution_id=None,
        parent_execution_id=None,
        task_id=None,
    ):
        bind_calls.append((run_id, attempt_id))
        return original_bind(
            run_id=run_id,
            attempt_id=attempt_id,
            execution_id=execution_id,
            parent_execution_id=parent_execution_id,
            task_id=task_id,
        )

    monkeypatch.setattr(boundary_module, "bind_active_execution_identity", _spy_bind)

    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()

    async def _fake_impl(task: Task) -> TaskResult:
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="execute")
    identity = resolve_root_task_identity(run_id=run_id, attempt_id=attempt_id)
    await execute_root_task(task, nexus_loop=loop, identity=identity)

    assert bind_calls == [(run_id, attempt_id)]


@pytest.mark.asyncio
async def test_direct_legacy_nexus_call_fails_without_upstream_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)
    run_id = mint_run_id()

    async def _fake_impl(task: Task) -> TaskResult:
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="legacy")

    with pytest.raises(RuntimeError, match="active ExecutionId required"):
        await loop.handle_task(task, run_id=run_id)


@pytest.mark.asyncio
async def test_nexus_fails_closed_on_active_identity_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)
    run_id = mint_run_id()
    other_run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    execution_id = mint_execution_id()

    async def _fake_impl(task: Task) -> TaskResult:
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="mismatch")
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_id=execution_id,
    )
    try:
        with pytest.raises(RuntimeError, match="run_id mismatch"):
            await loop.handle_task(task, run_id=other_run_id, attempt_id=attempt_id)
    finally:
        reset_active_execution_identity(token)


@pytest.mark.asyncio
async def test_unified_task_runner_mints_root_execution_id_per_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, ExecutionId | AttemptId | RunId] = {}
    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)

    async def _fake_impl(task: Task) -> TaskResult:
        run_id, attempt_id = require_active_execution_identity()
        captured["run_id"] = run_id
        captured["attempt_id"] = attempt_id
        captured["execution_id"] = require_active_execution_id()
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    runner = UnifiedTaskRunner(build_harness_root_task_execution_port(loop))
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="root")
    await runner.run_task(task)

    assert validate_execution_id(captured["execution_id"])
    assert captured["attempt_id"] is not None


@pytest.mark.asyncio
async def test_unified_task_runner_passes_same_concrete_attempt_to_nexus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_attempt_ids: list[AttemptId | None] = []
    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)

    original_handle_task = loop.handle_task

    async def _spy_handle_task(
        task: Task,
        *,
        run_id: RunId,
        attempt_id: AttemptId | None = None,
    ) -> TaskResult:
        seen_attempt_ids.append(attempt_id)
        return await original_handle_task(task, run_id=run_id, attempt_id=attempt_id)

    monkeypatch.setattr(loop, "handle_task", _spy_handle_task)

    async def _fake_impl(task: Task) -> TaskResult:
        run_id, attempt_id = require_active_execution_identity()
        seen_attempt_ids.append(attempt_id)
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    runner = UnifiedTaskRunner(build_harness_root_task_execution_port(loop))
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="attempt")
    await runner.run_task(task)

    assert len(seen_attempt_ids) == 2
    assert seen_attempt_ids[0] is not None
    assert seen_attempt_ids[0] == seen_attempt_ids[1]


@pytest.mark.asyncio
async def test_resume_checkpoint_preserves_attempt_mints_fresh_execution_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.runtime.long_running.execution_tree_checkpoint import (
        minimal_runtime_checkpoint,
    )
    from intergrax.runtime.long_running.models import TaskCheckpoint

    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    seen_execution_ids: list[ExecutionId] = []
    registry = AgentRegistry()
    loop = NexusLoop(registry, production_mode=False)

    async def _fake_impl(task: Task) -> TaskResult:
        active_run_id, active_attempt_id = require_active_execution_identity()
        seen_execution_ids.append(require_active_execution_id())
        assert active_run_id == run_id
        assert active_attempt_id == attempt_id
        return TaskResult(
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
        )

    monkeypatch.setattr(
        loop,
        "_handle_task_impl",
        with_runtime_event_metric_scope(_fake_impl),
    )
    runner = UnifiedTaskRunner(build_harness_root_task_execution_port(loop))
    task = Task(tenant_id="t1", user_id="u1", agent_id="agent-1", message="resume")
    checkpoint = TaskCheckpoint(
        task_id=task.task_id,
        tenant_id="t1",
        resume_token="rt_test",
        task_state=TaskState.WAITING_FOR_HUMAN,
        task_snapshot=task.model_dump(mode="json"),
        runtime=minimal_runtime_checkpoint(
            task_id=task.task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            root_execution_id=mint_execution_id(),
        ),
    )

    await runner.run_task(task, resume_checkpoint=checkpoint)
    await runner.run_task(task, resume_checkpoint=checkpoint)

    assert len(seen_execution_ids) == 2
    assert seen_execution_ids[0] != seen_execution_ids[1]
    assert validate_execution_id(seen_execution_ids[0])
    assert validate_execution_id(seen_execution_ids[1])


def _checkpoint(
    *,
    task_id: str,
    run_id: RunId,
    attempt_id: AttemptId,
) -> TaskCheckpoint:
    from intergrax.runtime.long_running.execution_tree_checkpoint import (
        minimal_runtime_checkpoint,
    )
    from intergrax.runtime.long_running.models import TaskCheckpoint

    return TaskCheckpoint(
        task_id=task_id,
        tenant_id="t1",
        resume_token="rt_identity",
        task_state=TaskState.WAITING_FOR_HUMAN,
        runtime=minimal_runtime_checkpoint(
            task_id=task_id,
            run_id=run_id,
            attempt_id=attempt_id,
            root_execution_id=mint_execution_id(),
        ),
    )


def test_resolve_root_task_identity_mints_new_ids_without_checkpoint() -> None:
    identity_a = resolve_root_task_identity()
    identity_b = resolve_root_task_identity()

    assert identity_a.run_id != identity_b.run_id
    assert identity_a.attempt_id != identity_b.attempt_id


def test_resolve_root_task_identity_mints_new_root_on_checkpoint_resume() -> None:
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    task_id = mint_task_id()
    checkpoint = _checkpoint(task_id=task_id, run_id=run_id, attempt_id=attempt_id)

    identity = resolve_root_task_identity(resume_checkpoint=checkpoint)

    assert identity.run_id == run_id
    assert identity.attempt_id == attempt_id
    assert checkpoint.runtime is not None
    checkpoint_root = checkpoint.runtime.execution_tree.entries[0].execution_id
    assert identity.execution_id != checkpoint_root


def test_resolve_root_task_identity_allows_matching_explicit_checkpoint_identity() -> None:
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    task_id = mint_task_id()
    checkpoint = _checkpoint(task_id=task_id, run_id=run_id, attempt_id=attempt_id)

    identity = resolve_root_task_identity(
        run_id=run_id,
        attempt_id=attempt_id,
        resume_checkpoint=checkpoint,
    )

    assert identity.run_id == run_id
    assert identity.attempt_id == attempt_id


def test_resolve_root_task_identity_rejects_conflicting_run_id() -> None:
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    task_id = mint_task_id()
    checkpoint = _checkpoint(task_id=task_id, run_id=run_id, attempt_id=attempt_id)

    with pytest.raises(ValueError, match="explicit run_id conflicts"):
        resolve_root_task_identity(
            run_id=mint_run_id(),
            resume_checkpoint=checkpoint,
        )


def test_resolve_root_task_identity_rejects_conflicting_attempt_id() -> None:
    run_id = mint_run_id()
    attempt_id = mint_attempt_id()
    task_id = mint_task_id()
    checkpoint = _checkpoint(task_id=task_id, run_id=run_id, attempt_id=attempt_id)

    with pytest.raises(ValueError, match="explicit attempt_id conflicts"):
        resolve_root_task_identity(
            attempt_id=mint_attempt_id(),
            resume_checkpoint=checkpoint,
        )


def test_execution_identity_from_checkpoint_rejects_missing_runtime() -> None:
    from intergrax.runtime.long_running.models import TaskCheckpoint
    from intergrax.runtime.long_running.resume_planner import (
        execution_identity_from_checkpoint,
    )

    checkpoint = TaskCheckpoint(
        task_id=mint_task_id(),
        tenant_id="t1",
        resume_token="rt_missing_runtime",
        task_state=TaskState.WAITING_FOR_HUMAN,
    )

    with pytest.raises(ValueError, match="missing canonical execution identity"):
        execution_identity_from_checkpoint(checkpoint)
