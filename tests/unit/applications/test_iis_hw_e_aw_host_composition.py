# © Artur Czarnecki. All rights reserved.

"""HW-E — Autonomous Work goals hosted on the host's own execution."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.autonomous_work_host_composition import (
    HostAutonomousWorkSettings,
    compose_host_autonomous_work,
)
from intergrax.contracts.autonomous_work import (
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
)
from intergrax.runtime.execution.execution_terminal_outcome_by_execution_id import (
    InMemoryExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.runtime.execution.host_task import HostTaskExecution
from intergrax.runtime.governance.default_root_execution_launcher import (
    DefaultRootExecutionLauncher,
)
from intergrax.runtime.task.task import Task
from tests.unit.autonomous_work.test_iis_w8_06_goal_integration import _Host, _woken
from tests.unit.autonomous_work.test_worker_execution_dispatch import (
    _TENANT,
    RecordingExecutionIntake,
    _explicit_allow_root_admission,
)

pytestmark = pytest.mark.unit


class _FailingIntake:
    async def dispatch(self, request):
        raise RuntimeError("delegate failed")


def _execution() -> HostTaskExecution:
    return HostTaskExecution(
        _agent_engine=MagicMock(),
        _agent_router=MagicMock(),
        _orchestration_executor=MagicMock(),
        _orchestration_triggers=frozenset(),
        _pipeline_capability_suffix=".pipeline",
        _ledger_factory=None,
        _run_budget=None,
        _root_authority_admission=_explicit_allow_root_admission(),
        _admit_root_governance_identity=MagicMock(),
    )


def _launch_through(monkeypatch: pytest.MonkeyPatch, intake) -> None:
    def launcher(self, task, *, execution_capacity_admission, goal_ref=None):
        return DefaultRootExecutionLauncher(
            root_authority_admission=self._root_authority_admission,
            execution_intake=intake,
            goal_ref=goal_ref,
        )

    monkeypatch.setattr(HostTaskExecution, "_launcher_for_task", launcher)


def _settings(host: _Host, *, task_tenant: str = _TENANT, **overrides: object) -> HostAutonomousWorkSettings:
    inputs = {key: value for key, value in host.inputs.items() if key not in ("tenant_id", "root_execution_launcher")}
    inputs["task_for_execution"] = lambda request, identity: Task(
        tenant_id=task_tenant,
        user_id=identity.principal_id,
        message="persistent goal",
    )
    inputs.update(overrides)
    return HostAutonomousWorkSettings(**inputs)


async def _dispatch(host: _Host, settings: HostAutonomousWorkSettings):
    goals = compose_host_autonomous_work(execution=_execution(), tenant_id=_TENANT, settings=settings)
    assert goals is not None
    wake_up, decision = _woken(host, goals)
    return await goals.dispatch_goal_work(wake_up=wake_up, decision=decision, request=host.goal_request(decision))


def test_nothing_is_composed_without_settings() -> None:
    assert compose_host_autonomous_work(execution=_execution(), tenant_id=_TENANT, settings=None) is None


@pytest.mark.asyncio
async def test_goal_work_runs_on_the_host_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _Host()
    intake = RecordingExecutionIntake()
    _launch_through(monkeypatch, intake)

    result = await _dispatch(host, _settings(host))

    assert result.disposition is WorkerExecutionDispatchDisposition.DISPATCHED
    assert [call.tenant_id for call in intake.calls] == [_TENANT]


@pytest.mark.asyncio
async def test_task_of_another_tenant_is_not_launched(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _Host()
    intake = RecordingExecutionIntake()
    _launch_through(monkeypatch, intake)

    result = await _dispatch(host, _settings(host, task_tenant="another-tenant"))

    assert result.rejection_reason is WorkerExecutionDispatchRejectionReason.RUNTIME_AUTHORITY_DENIED
    assert intake.calls == []


@pytest.mark.asyncio
async def test_failed_execution_keeps_its_execution_id(monkeypatch: pytest.MonkeyPatch) -> None:
    host = _Host()
    _launch_through(monkeypatch, _FailingIntake())

    result = await _dispatch(host, _settings(host))

    assert result.disposition is WorkerExecutionDispatchDisposition.FAILED
    assert result.correlation.execution_id is not None


def test_execution_outcome_is_bound_only_to_a_supplied_owner() -> None:
    host = _Host()
    without = compose_host_autonomous_work(execution=_execution(), tenant_id=_TENANT, settings=_settings(host))
    bound = compose_host_autonomous_work(
        execution=_execution(),
        tenant_id=_TENANT,
        settings=_settings(host, execution_outcome_read_port=InMemoryExecutionTerminalOutcomeByExecutionIdStore()),
    )

    assert "execution_outcome" in without.unbound_recovery_ports
    assert "execution_outcome" not in bound.unbound_recovery_ports
