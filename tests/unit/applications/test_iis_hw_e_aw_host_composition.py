# © Artur Czarnecki. All rights reserved.

"""HW-E — Autonomous Work goals hosted on the host's own execution."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.autonomous_work_host_composition import (
    HostAutonomousWorkSettings,
    compose_host_autonomous_work,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.autonomous_work.persistence import AutonomousWorkRepositories
from intergrax.contracts.autonomous_work import (
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
)
from intergrax.integrations.contracts.base import IntegrationConfigurationError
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

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


@pytest.fixture
def stub_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support.application_environment_test_support import stub_environment_llm_adapter

    stub_environment_llm_adapter(monkeypatch)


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


def _build_host(settings: HostAutonomousWorkSettings | None, **overrides: object):
    manifest = ApplicationManifest.lab(
        app_id="aw_host",
        name="AW Host",
        route_prefix="/v1/aw_host",
        env_prefix="AW_HOST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    arguments: dict[str, object] = {"tenant_id": _TENANT, "use_in_memory_trace": True}
    arguments.update(overrides)
    return build_harness_host_runtime(
        manifest,
        ApplicationEnvironmentProfile.lab_defaults(profile_id="aw_host"),
        autonomous_work=settings,
        **arguments,
    )


def test_shared_host_has_no_goals_by_default(stub_llm: None) -> None:
    runtime = _build_host(None)
    try:
        assert runtime.autonomous_work is None
    finally:
        runtime.close()


def test_shared_host_composes_goals_and_closes_their_repositories(
    stub_llm: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[AutonomousWorkRepositories] = []
    monkeypatch.setattr(AutonomousWorkRepositories, "close", lambda self: closed.append(self))
    settings = _settings(_Host(), production_mode=False)

    runtime = _build_host(settings)

    assert runtime.autonomous_work is not None
    assert closed == []
    runtime.close()
    assert closed == [settings.repositories]


@pytest.mark.parametrize("port", ["goal_evaluator", "authority_resolver", "task_for_execution"])
def test_shared_host_does_not_start_with_a_missing_port(stub_llm: None, port: str) -> None:
    with pytest.raises(IntegrationConfigurationError, match=port):
        _build_host(_settings(_Host(), production_mode=False, **{port: None}))


def test_shared_host_without_a_tenant_does_not_start(stub_llm: None) -> None:
    with pytest.raises(IntegrationConfigurationError, match="tenant"):
        _build_host(_settings(_Host(), production_mode=False), tenant_id=None)
