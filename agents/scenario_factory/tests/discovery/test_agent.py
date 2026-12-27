# © Artur Czarnecki. All rights reserved.

"""The STAGING contract and one interview turn through NexusLoop in LAB."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import pytest
from agents.scenario_factory.discovery.agent import DiscoveryAgent
from agents.scenario_factory.discovery.contract import CAPABILITY, build_agent_contract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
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

from .conftest import NOW, InMemoryRecords, ScriptedLLM, build_problem


@contextmanager
def _root_execution(run_id, tenant_id: str) -> Iterator[None]:
    execution_id = mint_execution_id()
    identity = bind_active_execution_identity(run_id=run_id, attempt_id=mint_attempt_id(), execution_id=execution_id)
    authority = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
    budget = bind_root_execution_budget(execution_id=execution_id, ledger=create_execution_budget_ledger(RunBudget()))
    governance = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id=tenant_id, workspace_id="ws-a", principal_id="user-1")
    )
    try:
        yield
    finally:
        reset_active_execution_governance_identity(governance)
        reset_active_execution_budget(budget)
        reset_active_execution_authority(authority)
        reset_active_execution_identity(identity)


async def _run(records: InMemoryRecords, tenant_id: str, command: Mapping[str, object]):
    registry = AgentRegistry()
    registry.register(
        DiscoveryAgent(records=records, llm_adapter=ScriptedLLM(), answering_actor_kind="HUMAN", clock=lambda: NOW)
    )
    loop = NexusLoop(registry, production_mode=False)
    task = Task(
        tenant_id=tenant_id,
        user_id="user-1",
        message=json.dumps(command),
        context=TaskContext(capability=CAPABILITY),
    )
    run_id = mint_run_id()
    with _root_execution(run_id, tenant_id):
        return await loop.handle_task(task, run_id=run_id)


@pytest.mark.unit
def test_contract_is_staging_and_not_production_eligible():
    contract = build_agent_contract()

    assert contract.lifecycle_state is AgentLifecycleState.STAGING
    assert contract.production_eligible is False


@pytest.mark.integration
async def test_nexus_loop_runs_start_and_answer_turns():
    records = InMemoryRecords(build_problem())
    start = {"action": "start", "problem_id": "problem-1", "discovery_id": "discovery-1"}

    started = await _run(records, "tenant-a", start)
    answered = await _run(
        records,
        "tenant-a",
        {**start, "action": "answer", "question_id": "q.truth/SC-1", "answer": "All are flagged"},
    )

    assert started.state == TaskState.COMPLETED
    assert answered.state == TaskState.COMPLETED
    assert records.records[("tenant-a", "ws-a", "discovery-1")][-1].version == 2


@pytest.mark.integration
async def test_nexus_loop_refuses_a_foreign_tenant():
    records = InMemoryRecords(build_problem())

    result = await _run(
        records, "tenant-b", {"action": "start", "problem_id": "problem-1", "discovery_id": "discovery-1"}
    )

    assert result.state != TaskState.COMPLETED
    assert records.records == {}
