# © Artur Czarnecki. All rights reserved.

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from intergrax.applications._shared.application_security_wiring import register_application_security_hooks
from intergrax.applications.contracts.environment_profile import ApplicationSecurityProfile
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
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.security.task_security_context import RESOURCE_TENANT_ID_METADATA_KEY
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


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.gate
async def test_nexus_loop_tenant_security_blocks_cross_tenant_resource_access() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, production_mode=False)
    register_application_security_hooks(
        loop,
        ApplicationSecurityProfile(
            prompt_defense_enabled=False,
            tool_injection_defense_enabled=False,
            retrieval_poisoning_defense_enabled=False,
            tenant_security_verify_enabled=True,
        ),
    )

    task = Task(
        tenant_id="tenant-a",
        user_id="user-1",
        message="hello",
        context=TaskContext(
            capability="echo.basic",
            metadata={RESOURCE_TENANT_ID_METADATA_KEY: "tenant-b"},
        ),
    )

    run_id = mint_run_id()
    with _upstream_root_execution(run_id, tenant_id="tenant-a", principal_id="user-1"):
        result = await loop.handle_task(task, run_id=run_id)

    assert result.state == TaskState.FAILED
    assert result.summary.validation.valid is False
    assert any("Tenant isolation" in error for error in result.summary.validation.errors)


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.gate
async def test_nexus_loop_tenant_security_allows_matching_tenant() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, production_mode=False)
    register_application_security_hooks(
        loop,
        ApplicationSecurityProfile(
            prompt_defense_enabled=False,
            tool_injection_defense_enabled=False,
            retrieval_poisoning_defense_enabled=False,
            tenant_security_verify_enabled=True,
        ),
    )

    task = Task(
        tenant_id="tenant-a",
        user_id="user-1",
        message="hello harness",
        context=TaskContext(
            capability="echo.basic",
            metadata={RESOURCE_TENANT_ID_METADATA_KEY: "tenant-a"},
        ),
    )

    run_id = mint_run_id()
    with _upstream_root_execution(run_id, tenant_id="tenant-a", principal_id="user-1"):
        result = await loop.handle_task(task, run_id=run_id)

    assert result.state == TaskState.COMPLETED
    assert "hello harness" in (result.answer or "")
