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
from intergrax.contracts.execution_phase import ExecutionPhase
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
def _upstream_root_execution(run_id: RunId, *, tenant_id: str, principal_id: str) -> Iterator[None]:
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
            tenant_id=tenant_id,
            workspace_id="ws-nexus-test",
            principal_id=principal_id,
        ),
    )
    try:
        yield
    finally:
        reset_active_execution_governance_identity(governance_token)
        reset_active_execution_budget(budget_token)
        reset_active_execution_authority(authority_token)
        reset_active_execution_identity(identity_token)


pytestmark = [pytest.mark.integration, pytest.mark.gate]


@pytest.mark.asyncio
async def test_planning_emits_decision_record_event() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(
        registry,
        emit_coordination_advisory=True,
        production_mode=False,
    )

    task = Task(
        tenant_id="t",
        user_id="u",
        message="hello",
        context=TaskContext(capability="echo.basic"),
    )
    run_id = mint_run_id()
    with _upstream_root_execution(run_id, tenant_id="t", principal_id="u"):
        result = await loop.handle_task(task, run_id=run_id)
    assert result.state == TaskState.COMPLETED
    events = loop._event_bus.history  # noqa: SLF001 — gate inspects published spine
    plan_events = [e for e in events if e.event_type is RuntimeEventType.PLAN_CREATED]
    assert plan_events, "expected PLAN_CREATED during planning"
    planning_event = next(
        (event for event in plan_events if "decision_record" in event.payload),
        None,
    )
    assert planning_event is not None, "expected decision record on explicit plan event"
    planning_decision = planning_event.payload["decision_record"]
    assert planning_decision.get("decision_type") == "nexus_planning"
    assert planning_decision.get("policy_action") == "allow"
    assert "classification" in planning_decision.get("metadata", {})
    assert "planner_source" in planning_decision.get("metadata", {})
    decision_events = [event for event in events if event.event_type is RuntimeEventType.DECISION_EMITTED]
    assert not any(event.phase is ExecutionPhase.PLANNING for event in decision_events), (
        "planning must not emit step-level DECISION_EMITTED"
    )
    advisory = [
        e
        for e in events
        if e.event_type is RuntimeEventType.TASK_PROGRESS
        and e.payload.get("event_kind") == "COORDINATION_PATTERN_ADVISORY"
    ]
    assert advisory, "expected coordination advisory when emit_coordination_advisory=True"
