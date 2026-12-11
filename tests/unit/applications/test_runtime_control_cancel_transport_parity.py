# © Artur Czarnecki. All rights reserved.

"""Runtime-control cancel parity between the HTTP and MCP transports (FRZ-HRN-08 row U, EQOA-A3-017).

Scope: cancel only. No transport exposes a pause entry point, and checkpoint resume is HTTP only,
so this proves nothing about parity of those two operations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("fastmcp")

from intergrax.applications._shared.mcp_host_execution_transport_cancel import (  # noqa: E402
    request_governed_cancel_for_bound_mcp_task,
)
from intergrax.contracts.control_plane_mutation import ControlPlaneMutationRequest
from intergrax.contracts.execution_identity import RunId, TaskId, mint_run_id, mint_task_id
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)
from intergrax.runtime.task.active_task_registry import ActiveTaskRegistry
from tests.unit.applications.harness_canonical_task_routes_test_support import (
    mount_canonical_harness_task_routes_for_tests,
)
from tests.unit.applications.test_task_control_governed_cancel import (
    _OTHER_TENANT,
    _TENANT,
    _FakeIdentityProvider,
    _principal,
    _RecordingEvaluator,
    _task,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TRANSPORTS = ("http", "mcp")


@dataclass(frozen=True)
class _Observed:
    accepted: bool
    cancellation_requested: bool
    evaluated: list[ControlPlaneMutationRequest]


@pytest.fixture(autouse=True)
def _clear_registry() -> None:
    ActiveTaskRegistry.clear_for_tests()


def _http_cancel(task_id: TaskId, run_id: RunId, boundary: ControlPlaneMutationAuthorizationBoundary) -> bool:
    app = FastAPI()
    app.state.harness_auth = HarnessAuthState(
        identity_provider=_FakeIdentityProvider(),
        require_api_key=False,
        resolved_api_key=None,
        tenant_required=True,
    )
    mount_canonical_harness_task_routes_for_tests(app, mutation_boundary=boundary)
    response = TestClient(app).post(
        f"/v1/tasks/{task_id}/cancel",
        json={"mutation_id": "http-cancel-1", "run_id": str(run_id)},
        headers={"Authorization": "Bearer valid-bearer"},
    )
    return response.status_code == 200


async def _cancel_over(
    transport: str,
    *,
    task_id: TaskId,
    run_id: RunId,
    task_tenant: str = _TENANT,
    decision: PolicyDecision | None = None,
) -> _Observed:
    ActiveTaskRegistry.clear_for_tests()
    task = _task(tenant_id=task_tenant)
    task.task_id = task_id
    await ActiveTaskRegistry.register(task, run_id)
    evaluator = _RecordingEvaluator() if decision is None else _RecordingEvaluator(decision)
    boundary = ControlPlaneMutationAuthorizationBoundary(evaluator=evaluator)
    if transport == "http":
        accepted = _http_cancel(task_id, run_id, boundary)
    else:
        accepted = await request_governed_cancel_for_bound_mcp_task(
            task=task, principal=_principal(), mutation_boundary=boundary
        )
    return _Observed(accepted, CancellationCoordinator.is_requested(task.metadata), evaluator.calls)


def _authorization_view(request: ControlPlaneMutationRequest) -> dict[str, Any]:
    """The authorization input without the per-request keys a transport chooses itself."""
    view = request.model_dump(mode="json", exclude={"mutation_id", "principal"})
    view["principal"] = (request.principal.tenant_id, request.principal.user_id)
    return view


@pytest.mark.asyncio
async def test_allowed_cancel_has_the_same_authorization_input_and_effect() -> None:
    task_id, run_id = mint_task_id(), mint_run_id()
    http, mcp = [await _cancel_over(t, task_id=task_id, run_id=run_id) for t in _TRANSPORTS]
    for observed in (http, mcp):
        assert observed.accepted and observed.cancellation_requested
        assert len(observed.evaluated) == 1
    assert _authorization_view(http.evaluated[0]) == _authorization_view(mcp.evaluated[0])


@pytest.mark.asyncio
async def test_denied_cancel_has_no_effect_on_either_transport() -> None:
    task_id, run_id = mint_task_id(), mint_run_id()
    deny = PolicyDecision(action=PolicyAction.DENY, reason="deny_cancel")
    for transport in _TRANSPORTS:
        observed = await _cancel_over(transport, task_id=task_id, run_id=run_id, decision=deny)
        assert not observed.accepted, transport
        assert not observed.cancellation_requested, transport
        assert len(observed.evaluated) == 1, transport


@pytest.mark.asyncio
async def test_cross_tenant_cancel_is_refused_before_policy_on_either_transport() -> None:
    task_id, run_id = mint_task_id(), mint_run_id()
    for transport in _TRANSPORTS:
        observed = await _cancel_over(transport, task_id=task_id, run_id=run_id, task_tenant=_OTHER_TENANT)
        assert not observed.accepted, transport
        assert not observed.cancellation_requested, transport
        assert not observed.evaluated, transport
