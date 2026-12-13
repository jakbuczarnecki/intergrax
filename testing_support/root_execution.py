# © Artur Czarnecki. All rights reserved.

"""Test-only helper: run NexusLoop.handle_task under the root execution its caller must bind."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import (
    RunId,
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
from intergrax.runtime.task.task import Task, TaskResult


@contextmanager
def upstream_root_execution(run_id: RunId, *, task: Task) -> Iterator[None]:
    """Bind identity, authority, budget and governance identity for one root execution."""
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
            tenant_id=task.tenant_id,
            workspace_id="ws-test",
            principal_id=task.user_id,
        ),
    )
    try:
        yield
    finally:
        reset_active_execution_governance_identity(governance_token)
        reset_active_execution_budget(budget_token)
        reset_active_execution_authority(authority_token)
        reset_active_execution_identity(identity_token)


async def handle_task_in_root_execution(loop: NexusLoop, task: Task) -> TaskResult:
    run_id = mint_run_id()
    with upstream_root_execution(run_id, task=task):
        return await loop.handle_task(task, run_id=run_id)


__all__ = ["handle_task_in_root_execution", "upstream_root_execution"]
