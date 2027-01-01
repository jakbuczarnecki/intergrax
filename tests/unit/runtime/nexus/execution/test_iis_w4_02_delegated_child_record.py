# © Artur Czarnecki. All rights reserved.

"""IIS-W4-02 / IIS-W4-01: what a delegated graph node is admitted and recorded as."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.delegation import DelegationSpec
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    ExecutionId,
    mint_run_id,
    mint_task_id,
    require_active_execution_id,
    require_active_execution_identity,
)
from intergrax.contracts.execution_lineage import ExecutionLineageAttemptScope
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.authority.policy import (
    ChildAuthorityContext,
    ChildAuthorityResolution,
    DefaultStrictAuthorityPolicy,
)
from intergrax.runtime.execution.lineage.persistence import InMemoryExecutionLineagePersistence
from intergrax.runtime.execution.request import ExecutionRequest
from intergrax.runtime.execution.runtime import (
    ExecutionRuntime,
    RootExecutionContext,
    RootExecutionOptions,
    resolve_root_execution_context,
)
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.governance.active_execution_authority import (
    peek_active_effective_delegation,
    require_active_execution_authority,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    peek_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.execution.execution_graph import ExecutionGraph, ExecutionNode, ExecutionNodeStatus
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.no_ci]

_PRINCIPAL = ActiveExecutionGovernanceIdentity(tenant_id="t1", workspace_id="ws-1", principal_id="user-1")


class _RecordingPolicy:
    def __init__(self) -> None:
        self.resolutions: list[ChildAuthorityResolution] = []

    def resolve_child_authority(self, context: ChildAuthorityContext) -> ChildAuthorityResolution:
        resolution = DefaultStrictAuthorityPolicy().resolve_child_authority(context)
        self.resolutions.append(resolution)
        return resolution


@dataclass
class _Seen:
    execution_id: ExecutionId
    run_id: str
    attempt_id: str
    authority: object
    delegation: object
    principal: ActiveExecutionGovernanceIdentity | None


async def _run_delegated_node(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_Seen, RootExecutionContext, _RecordingPolicy, InMemoryExecutionLineagePersistence]:
    seen: list[_Seen] = []

    async def _execute(
        self: StrategyExecutionRouter,
        request: ExecutionRequest[RuntimeRequest, AgentExecutionResult],
    ) -> SimpleNamespace:
        run_id, attempt_id = require_active_execution_identity()
        seen.append(
            _Seen(
                execution_id=require_active_execution_id(),
                run_id=run_id,
                attempt_id=attempt_id,
                authority=require_active_execution_authority(),
                delegation=peek_active_effective_delegation(),
                principal=peek_active_execution_governance_identity(),
            )
        )
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=request.input.agent_id,
                run_id=str(mint_run_id()),
                status=AgentExecutionStatus.COMPLETED,
                summary="done",
                structured_data={"answer": "done"},
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", _execute)
    registry = AgentRegistry()
    registry.register(EchoAgent())
    policy = _RecordingPolicy()
    executor = GraphExecutor(registry, authority_policy=policy)
    node = ExecutionNode(
        node_id="delegated",
        agent_id="echo",
        capability="echo.basic",
        delegation=DelegationSpec(child_agent_id="echo", max_llm_calls=2, permission_scopes=("read",)),
    )
    graph = ExecutionGraph(graph_id="g1", task_id="task1", nodes=[node])
    task = Task(tenant_id="t1", user_id="user-1", message="delegate", context=TaskContext(capability="echo.basic"))
    graph.task_id = task.task_id
    root = resolve_root_execution_context(
        RootExecutionOptions(
            authority=ParentExecutionAuthority.scoped(("read", "write")),
            tenant_id="t1",
            task_id=mint_task_id(),
        )
    )
    lineage = InMemoryExecutionLineagePersistence()

    class _GraphDelegate:
        async def execute(self, _request: str) -> str:
            await executor.execute(graph, task)
            return "done"

    principal = bind_active_execution_governance_identity(_PRINCIPAL)
    try:
        await ExecutionRuntime[str, str](
            _GraphDelegate(),
            run_budget=RunBudget(max_llm_calls=10),
            execution_lineage_persistence=lineage,
        ).execute("root", root)
    finally:
        reset_active_execution_governance_identity(principal)

    assert node.status is ExecutionNodeStatus.COMPLETED
    (child,) = seen
    return child, root, policy, lineage


@pytest.mark.asyncio
async def test_recorded_delegated_child_has_the_causal_identity_it_ran_under(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child, root, _, lineage = await _run_delegated_node(monkeypatch)

    assert (child.run_id, child.attempt_id) == (root.run_id, root.attempt_id)
    assert child.execution_id != root.execution_id
    scope = ExecutionLineageAttemptScope(
        tenant_id="t1", task_id=root.task_id, run_id=root.run_id, attempt_id=root.attempt_id
    )
    recorded = lineage.list_admissions_for_attempt(scope, limit=10).admissions
    assert {(item.execution_id, item.parent_execution_id) for item in recorded} == {
        (root.execution_id, None),
        (child.execution_id, root.execution_id),
    }


@pytest.mark.asyncio
async def test_delegated_node_runs_under_the_very_resolution_of_the_configured_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child, _, policy, _ = await _run_delegated_node(monkeypatch)

    (resolution,) = policy.resolutions
    assert resolution.effective_delegation is not None
    assert resolution.effective_delegation.requested_permission_scopes == ("read",)
    assert child.authority is resolution.authority
    assert child.delegation is resolution.effective_delegation


@pytest.mark.asyncio
async def test_agent_role_of_a_delegated_node_never_becomes_the_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child, _, _, _ = await _run_delegated_node(monkeypatch)

    assert child.principal == _PRINCIPAL
