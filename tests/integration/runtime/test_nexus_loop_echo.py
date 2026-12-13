# © Artur Czarnecki. All rights reserved.

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    RunId,
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState

from echo.echo_agent import EchoAgent


@contextmanager
def _upstream_root_execution(run_id: RunId) -> Iterator[None]:
    """Bind the root execution context that NexusLoop.handle_task requires from its caller."""
    execution_id = mint_execution_id()
    identity_token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
    )
    authority_token = bind_active_execution_authority(
        ParentExecutionAuthority.unrestricted_root(),
    )
    budget_token = bind_root_execution_budget(
        execution_id=execution_id,
        ledger=create_execution_budget_ledger(RunBudget()),
    )
    governance_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(
            tenant_id="t1",
            workspace_id="ws-echo",
            principal_id="u1",
        ),
    )
    try:
        yield
    finally:
        reset_active_execution_governance_identity(governance_token)
        reset_active_execution_budget(budget_token)
        reset_active_execution_authority(authority_token)
        reset_active_execution_identity(identity_token)


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.gate
async def test_nexus_loop_runs_echo_agent():
    registry = AgentRegistry()
    agent = EchoAgent()
    registry.register(agent)

    loop = NexusLoop(registry, production_mode=False)
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="hello harness",
        context=TaskContext(capability="echo.basic"),
    )

    run_id = mint_run_id()
    with _upstream_root_execution(run_id):
        result = await loop.handle_task(task, run_id=run_id)

    assert result.state == TaskState.COMPLETED
    assert "hello harness" in result.answer
    assert result.agent_id == "echo"
    assert result.metadata.get("validation_valid") is True
    assert result.metadata.get("execution_cost") == 0.0
    assert result.execution_result is not None
    # The root execution budget is bound and EchoAgent makes no model call: the ledger difference
    # is a measured zero (not unknown), so nothing is unmeasured.
    assert result.execution_result.cost == 0.0
    assert result.summary.metrics.unmeasured_executions == 0
    assert result.metadata.get("runtime_events", 0) > 0
    assert len(loop.event_bus.history) > 0
    assert loop.event_bus.history[0].event_type == RuntimeEventType.TASK_CREATED
    assert loop.event_bus.history[-1].event_type == RuntimeEventType.TASK_COMPLETED


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.gate
async def test_nexus_loop_echo_emits_lifecycle_trace():
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, production_mode=False)
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="lifecycle check",
        context=TaskContext(capability="echo.basic"),
    )

    run_id = mint_run_id()
    with _upstream_root_execution(run_id):
        await loop.handle_task(task, run_id=run_id)

    emitter = loop.trace_emitter
    assert emitter is not None
    lifecycle_states = {event.tags.get("task_state") for event in emitter.events if event.step == "task_lifecycle"}
    assert TaskState.CLASSIFIED.value in lifecycle_states
    assert TaskState.PLANNED.value in lifecycle_states
    assert TaskState.RUNNING.value in lifecycle_states
    assert TaskState.VALIDATING.value in lifecycle_states
    assert TaskState.COMPLETED.value in lifecycle_states


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.gate
async def test_nexus_loop_persists_cost_in_trace(tmp_path):
    from intergrax.runtime.nexus.tracing.sqlite_run_trace_store import SQLiteRunTraceStore

    db_path = tmp_path / "trace.db"
    trace_store = SQLiteRunTraceStore(db_path=db_path)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, trace_store=trace_store, production_mode=False)

    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="cost trace",
        context=TaskContext(capability="echo.basic"),
    )
    run_id = mint_run_id()
    with _upstream_root_execution(run_id):
        result = await loop.handle_task(task, run_id=run_id)

    persisted = trace_store.read_run(run_id, "t1")
    assert persisted.metadata.stats.llm_usage.get("cost") == 0.0
    assert persisted.metadata.stats.llm_usage.get("unmeasured_executions") == 0
    assert "total_tokens" in persisted.metadata.stats.llm_usage
    assert result.metadata.get("execution_cost") == 0.0
