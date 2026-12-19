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
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from testing_support.agent_registry_bootstrap import build_research_registry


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


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.gate
async def test_nexus_loop_research_pipeline_via_uaep():
    loop = NexusLoop(build_research_registry(), production_mode=False)
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="competitors in renewable energy Poland",
        context=TaskContext(capability="research.pipeline", intent="research_summarize"),
    )

    run_id = mint_run_id()
    with _upstream_root_execution(run_id, tenant_id="t1", principal_id="u1"):
        result = await loop.handle_task(task, run_id=run_id)

    assert result.state in {TaskState.COMPLETED, TaskState.PARTIALLY_COMPLETED}
    assert result.answer
    assert result.metadata.get("validation_valid") is True
