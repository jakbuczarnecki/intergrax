# © Artur Czarnecki. All rights reserved.

"""ECS-S1-10: the strict post-run governance contract holds on the real UAEP execution path.

Every run below goes through ``NexusLoop`` into ``UAEPExecutor.execute`` (spied, so a run that
bypassed UAEP would fail); the binding, run record store and governance service are the real
strict composition, wrapped only to record call order, tenants and to inject failures.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.governance.post_run_governance_binding import PostRunGovernanceBinding
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.policy.policy_engine import PolicyEngine
from intergrax.runtime.task.task import TaskState
from tests.qualification.prod_q.test_prod_q_ec06_strict_post_run_governance_nexus_loop import (
    _BLOCKED,
    _assert_refused,
    _record_terminal,
    _spy,
    _strict_loop,
    _task,
    _TwoStepAgent,
)
from tests.unit.runtime.governance.test_gov_x2_r3_post_run_tenant_contract import (
    _RecordingGovernanceService,
    _UaepPostRunTenantAgent,
)

pytestmark = pytest.mark.integration


def _spy_uaep(monkeypatch: pytest.MonkeyPatch, calls: list[str], tenants: list[str]) -> None:
    original = UAEPExecutor.execute

    async def _execute(self: UAEPExecutor, agent: object, request: RuntimeRequest, *args: object, **kw: object):  # type: ignore[no-untyped-def]
        calls.append("uaep")
        tenants.append(str(request.tenant_id))
        return await original(self, agent, request, *args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(UAEPExecutor, "execute", _execute)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_steps", "expected_terminal"),
    [(2, "terminal:completed"), (1, "terminal:failed")],
)
async def test_uaep_run_saves_then_evaluates_then_reaches_the_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_steps: int, expected_terminal: str
) -> None:
    calls: list[str] = []
    _spy_uaep(monkeypatch, calls, [])
    _record_terminal(monkeypatch, calls)
    agent = _TwoStepAgent()
    run_task, _binding, _ckpt = _strict_loop(tmp_path, agent, max_steps=max_steps, transform=_spy(calls))

    result = await run_task(_task(agent), run_id=mint_run_id())

    # One evaluation only: the executor holds no authority of its own when the binding is armed.
    assert calls == ["uaep", "save", "evaluate", expected_terminal]
    assert (result.state is TaskState.COMPLETED) is (max_steps == 2)


@pytest.mark.asyncio
async def test_uaep_block_fails_the_run_and_withholds_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _spy_uaep(monkeypatch, calls, [])
    agent = _TwoStepAgent()
    run_task, _binding, _ckpt = _strict_loop(tmp_path, agent, max_steps=1)

    result = await run_task(_task(agent), run_id=mint_run_id())

    assert calls == ["uaep"]
    _assert_refused(result, _BLOCKED)


class _TenantSpyService:
    """Delegates to the real governance service and records what it is asked to judge."""

    def __init__(self, inner: object, seen: list[tuple[str, str, str]]) -> None:
        self._inner = inner
        self._seen = seen

    def evaluate(self, tenant_id: str, run_id: str, agent_id: str) -> object:
        self._seen.append((tenant_id, run_id, agent_id))
        return self._inner.evaluate(tenant_id, run_id, agent_id)  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_gov_x2_r3_03_uaep_post_run_governance_evaluates_the_request_tenant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tenant the UAEP request carries is the tenant the strict post-run authority evaluates."""
    seen: list[tuple[str, str, str]] = []
    request_tenants: list[str] = []
    _spy_uaep(monkeypatch, [], request_tenants)

    def _wrap(binding: PostRunGovernanceBinding) -> PostRunGovernanceBinding:
        return dataclasses.replace(
            binding,
            governance_service=_TenantSpyService(binding.governance_service, seen),  # type: ignore[arg-type]
        )

    agent = _TwoStepAgent()
    run_task, _binding, _ckpt = _strict_loop(tmp_path, agent, max_steps=2, transform=_wrap)
    run_id = mint_run_id()

    result = await run_task(_task(agent), run_id=run_id)

    assert result.state is TaskState.COMPLETED, result
    assert request_tenants == ["t1"]
    assert seen == [("t1", run_id, agent.get_contract().id)]


@pytest.mark.asyncio
async def test_uaep_run_of_another_tenant_is_never_evaluated_as_the_bound_tenant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative: a request tenant that differs from the bound tenant is refused, not re-labelled."""
    calls: list[str] = []
    _record_terminal(monkeypatch, calls)
    agent = _TwoStepAgent()
    run_task, binding, _ckpt = _strict_loop(tmp_path, agent, max_steps=2, transform=_spy(calls))
    other = _task(agent)
    other.tenant_id = "t2"
    run_id = mint_run_id()

    result = await run_task(other, run_id=run_id)

    _assert_refused(result, "post-run governance: run record save failed: ReplayStoreTenantMismatchError")
    # The tenant mismatch stops at save: nothing was evaluated and nothing recorded under t1.
    assert calls == ["save", "terminal:failed"]
    with pytest.raises(LookupError):
        binding.run_record_store.get("t1", run_id)


async def _execute_uaep(service: object, request: RuntimeRequest) -> None:
    executor = UAEPExecutor(
        event_bus=RuntimeEventBus(),
        policy_engine=PolicyEngine(),
        governance_service=service,
    )
    token = bind_active_execution_identity(
        run_id=str(request.run_id), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    try:
        await executor.execute(_UaepPostRunTenantAgent(), request)
    finally:
        reset_active_execution_identity(token)


def _uaep_request(tenant_id: str, **fields: object) -> RuntimeRequest:
    return RuntimeRequest(
        tenant_id=tenant_id,
        user_id="u1",
        session_id="s1",
        agent_id="uaep-post-run-tenant",
        message="hi",
        task_id=mint_task_id(),
        run_id=mint_run_id(),
        **fields,  # type: ignore[arg-type]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("request_tenant", ["tenant_B", "tenant_C"])
async def test_uaep_executor_service_receives_exactly_the_request_tenant(request_tenant: str) -> None:
    service = _RecordingGovernanceService()

    await _execute_uaep(service, _uaep_request(request_tenant))

    assert [call[0] for call in service.calls] == [request_tenant]


@pytest.mark.asyncio
async def test_uaep_executor_rejects_a_metadata_tenant_that_differs_from_the_request() -> None:
    service = _RecordingGovernanceService()

    with pytest.raises(ValueError, match="cannot override"):
        await _execute_uaep(service, _uaep_request("tenant_B", metadata={"tenant_id": "tenant_A"}))

    assert service.calls == []
