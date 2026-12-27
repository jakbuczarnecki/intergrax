"""ECS-S5-42: the execution-bound catalog run request carries the host-bound canonical identity."""

from __future__ import annotations

from typing import cast

import pytest
from intergrax.contracts.agent_run import PrincipalType, RequestIdentity
from intergrax.contracts.execution_bound_catalog_tool_invocation import (
    ExecutionBoundCatalogToolInvokeRequest,
)
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.runtime.nexus.agents.catalog_declarative_invoker import (
    CatalogDeclarativeRunBinding,
)
from intergrax.runtime.nexus.tools.invoker import RuntimeToolInvoker
from intergrax.runtime.nexus.tools.nexus_execution_bound_catalog_tool_invoker import (
    NexusExecutionBoundCatalogToolInvoker,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from pydantic import BaseModel

pytestmark = pytest.mark.unit


class _Input(BaseModel):
    pass


def _request(tenant_id: str = "tenant-a") -> ExecutionBoundCatalogToolInvokeRequest:
    return ExecutionBoundCatalogToolInvokeRequest(
        tool_id="tool.one",
        input=_Input(),
        tenant_id=tenant_id,
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        agent_id="agent-1",
        step_id="step-1",
    )


def _invoker(binding: CatalogDeclarativeRunBinding) -> NexusExecutionBoundCatalogToolInvoker:
    return NexusExecutionBoundCatalogToolInvoker(
        tool_invoker=cast(RuntimeToolInvoker, object()),
        policy_bundle=RuntimePolicyBundle(),
        caller_agent_id="agent-1",
        binding=binding,
    )


def _identity() -> RequestIdentity:
    return RequestIdentity(tenant_id="tenant-a", user_id="svc-1", principal_type=PrincipalType.SERVICE)


def test_run_request_carries_the_bound_canonical_identity() -> None:
    identity = _identity()
    binding = CatalogDeclarativeRunBinding(user_id="svc-1", canonical_identity=identity)

    state = _invoker(binding).build_runtime_state(_request())

    assert state.request.canonical_identity == identity


def test_user_id_alone_never_becomes_an_identity() -> None:
    state = _invoker(CatalogDeclarativeRunBinding(user_id="svc-1")).build_runtime_state(_request())

    assert state.request.canonical_identity is None


def test_bound_identity_of_another_tenant_is_refused() -> None:
    binding = CatalogDeclarativeRunBinding(user_id="svc-1", canonical_identity=_identity())

    with pytest.raises(ValueError, match="conflicts with the carried canonical identity"):
        _invoker(binding).build_runtime_state(_request(tenant_id="tenant-b"))
