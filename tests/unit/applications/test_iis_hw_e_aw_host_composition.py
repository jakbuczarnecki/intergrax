# © Artur Czarnecki. All rights reserved.

"""HW-E — Autonomous Work goals hosted on the host's own execution."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.autonomous_work_host_composition import (
    HostAutonomousWorkSettings,
    compose_host_autonomous_work,
    resolve_host_execution_outcome_store,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.autonomous_work.persistence import AutonomousWorkRepositories
from intergrax.autonomous_work.worker_recovery_orchestration_service import _episode_from_request
from intergrax.contracts.autonomous_work import (
    WorkerExecutionDispatchDisposition,
    WorkerExecutionDispatchRejectionReason,
    WorkerLifecycleState,
)
from intergrax.contracts.autonomous_work.recovery_orchestration import (
    RecoveryEpisodeStatus,
    WorkerRecoveryOrchestrationDisposition,
)
from intergrax.contracts.execution.execution_terminal_outcome_by_execution_id import (
    ExecutionTerminalOutcomeByExecutionIdDisposition,
)
from intergrax.contracts.execution_identity import require_active_execution_identity
from intergrax.integrations._shared.in_memory_document_store import InMemoryDocumentStore
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.runtime.execution.document_store_execution_terminal_outcome_by_execution_id import (
    DocumentStoreExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.runtime.execution.execution_terminal_outcome_by_execution_id import (
    InMemoryExecutionTerminalOutcomeByExecutionIdStore,
)
from intergrax.runtime.execution.host_task import HostTaskExecution, TaskBoundAgenticDelegate
from intergrax.runtime.governance.default_root_execution_launcher import (
    DefaultRootExecutionLauncher,
)
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from tests.unit.autonomous_work.test_iis_w8_06_goal_integration import _Host, _recovery_request, _woken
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


def _recovery_of(host: _Host, goals, execution_id):
    """An episode whose attempt was launched and not yet reconciled (the crash window)."""
    request, dispatch_request = _recovery_request(host)
    episodes = host.repositories.worker_recovery_episode
    episode = episodes.create_or_get(_episode_from_request(request, started_at=host.now)).episode
    episode = episodes.claim_attempt(
        recovery_episode_id=episode.recovery_episode_id,
        attempt_number=1,
        expected_revision=episode.revision,
        claimed_at=host.now,
    ).episode
    episodes.record_execution(
        recovery_episode_id=episode.recovery_episode_id,
        attempt_number=1,
        expected_revision=episode.revision,
        execution_id=execution_id,
        recorded_at=host.now,
    )
    return goals.recover(request, dispatch_request=dispatch_request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fails", "disposition", "status", "reason"),
    [
        (
            False,
            WorkerRecoveryOrchestrationDisposition.RESUMED,
            RecoveryEpisodeStatus.SUCCEEDED,
            "execution_terminal_success",
        ),
        (True, WorkerRecoveryOrchestrationDisposition.FAILED, RecoveryEpisodeStatus.PENDING, None),
    ],
)
async def test_recovery_reads_how_the_host_execution_really_ended(
    stub_llm: None, monkeypatch: pytest.MonkeyPatch, fails: bool, disposition, status, reason
) -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    settings = _goal_settings(host)
    if fails:

        async def explode(self, request):
            raise RuntimeError("agent failed")

        monkeypatch.setattr(TaskBoundAgenticDelegate, "execute", explode)
    runtime = _build_host(settings)
    try:
        goals = runtime.autonomous_work
        assert "execution_outcome" not in goals.unbound_recovery_ports
        wake_up, decision = _woken(host, goals)
        dispatched = await goals.dispatch_goal_work(
            wake_up=wake_up, decision=decision, request=host.goal_request(decision)
        )
        execution_id = dispatched.correlation.execution_id
        assert execution_id is not None
        recorded = runtime.execution.terminal_outcome_store.get_recorded_disposition(execution_id)
        assert recorded is not None
        assert recorded.value == ("FAILED" if fails else "SUCCEEDED")

        result = await _recovery_of(host, goals, execution_id)

        assert result.disposition is disposition
        assert result.episode.status is status
        assert result.episode.terminal_reason == reason
    finally:
        runtime.close()


def _goal_settings(host: _Host) -> HostAutonomousWorkSettings:
    return _settings(
        host,
        production_mode=False,
        task_for_execution=lambda request, identity: Task(
            tenant_id=_TENANT,
            user_id=identity.principal_id,
            message="persistent goal",
            agent_id="echo",
            context=TaskContext(capability="echo.basic"),
        ),
    )


def _end_host_runs_in(monkeypatch: pytest.MonkeyPatch, state: TaskState) -> None:
    """The real host launches the run; only the delegated work's result is chosen."""

    async def finish(self, request):
        return TaskResult(
            task_id=self._task.task_id,
            run_id=require_active_execution_identity()[0],
            state=state,
            answer=state.value,
            agent_id=self._task.agent_id,
            authoritative_decision_exposure=(
                None if state is TaskState.WAITING_FOR_HUMAN else terminal_task_result_exposure_no_decision_gate()
            ),
        )

    monkeypatch.setattr(TaskBoundAgenticDelegate, "execute", finish)


@pytest.mark.asyncio
async def test_recovery_attempt_that_succeeds_resumes_the_goal(stub_llm: None, monkeypatch: pytest.MonkeyPatch) -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    _end_host_runs_in(monkeypatch, TaskState.COMPLETED)
    runtime = _build_host(_goal_settings(host))
    try:
        request, dispatch_request = _recovery_request(host)

        result = await runtime.autonomous_work.recover(request, dispatch_request=dispatch_request)

        assert result.disposition is WorkerRecoveryOrchestrationDisposition.RESUMED
        assert result.episode.status is RecoveryEpisodeStatus.SUCCEEDED
        assert result.episode.attempt_count == 1
    finally:
        runtime.close()


@pytest.mark.asyncio
async def test_recovery_attempt_whose_task_fails_is_counted_and_not_resumed(
    stub_llm: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    _end_host_runs_in(monkeypatch, TaskState.FAILED)
    runtime = _build_host(_goal_settings(host))
    try:
        goals = runtime.autonomous_work
        request, dispatch_request = _recovery_request(host)

        first = await goals.recover(request, dispatch_request=dispatch_request)

        assert first.disposition is WorkerRecoveryOrchestrationDisposition.FAILED
        assert first.resume_intent is None
        assert first.episode.status is RecoveryEpisodeStatus.PENDING
        assert first.episode.attempt_count == 1
        assert first.episode.last_failure_ref is not None

        second = await goals.recover(request, dispatch_request=dispatch_request)

        assert second.disposition is WorkerRecoveryOrchestrationDisposition.LIMIT_EXCEEDED
        assert second.resume_intent is None
        assert second.episode.status is RecoveryEpisodeStatus.FAILED
        assert second.episode.attempt_count == 2
        assert second.episode.last_execution_id != first.episode.last_execution_id
    finally:
        runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ended", "disposition", "status"),
    [
        (
            ExecutionTerminalOutcomeByExecutionIdDisposition.SUCCEEDED,
            WorkerRecoveryOrchestrationDisposition.RESUMED,
            RecoveryEpisodeStatus.SUCCEEDED,
        ),
        (
            ExecutionTerminalOutcomeByExecutionIdDisposition.FAILED,
            WorkerRecoveryOrchestrationDisposition.FAILED,
            RecoveryEpisodeStatus.PENDING,
        ),
    ],
)
async def test_recovery_attempt_waiting_for_a_person_is_settled_later(
    stub_llm: None, monkeypatch: pytest.MonkeyPatch, ended, disposition, status
) -> None:
    host = _Host(lifecycle_state=WorkerLifecycleState.WORKING)
    _end_host_runs_in(monkeypatch, TaskState.WAITING_FOR_HUMAN)
    runtime = _build_host(_goal_settings(host))
    try:
        goals = runtime.autonomous_work
        request, dispatch_request = _recovery_request(host)

        waiting = await goals.recover(request, dispatch_request=dispatch_request)
        again = await goals.recover(request, dispatch_request=dispatch_request)

        for result in (waiting, again):
            assert result.disposition is WorkerRecoveryOrchestrationDisposition.ATTEMPT_DISPATCHED
            assert result.resume_intent is None
            assert result.episode.status is RecoveryEpisodeStatus.IN_PROGRESS
            assert result.episode.attempt_count == 1

        # The answered run ends; its ending is written to the host's own store.
        runtime.execution.terminal_outcome_store.record_terminal_disposition(waiting.episode.last_execution_id, ended)
        settled = await goals.recover(request, dispatch_request=dispatch_request)

        assert settled.disposition is disposition
        assert settled.episode.status is status
        assert settled.episode.attempt_count == 1
    finally:
        runtime.close()


class _DurableDocumentStore(InMemoryDocumentStore):
    survives_process_restart = True


@pytest.mark.parametrize(
    ("document_store", "production_mode", "expected"),
    [
        (None, True, None),
        (InMemoryDocumentStore(), True, None),
        (_DurableDocumentStore(), True, DocumentStoreExecutionTerminalOutcomeByExecutionIdStore),
        (InMemoryDocumentStore(), False, DocumentStoreExecutionTerminalOutcomeByExecutionIdStore),
        (None, False, InMemoryExecutionTerminalOutcomeByExecutionIdStore),
    ],
)
def test_production_never_records_endings_in_process_memory(document_store, production_mode, expected) -> None:
    store = resolve_host_execution_outcome_store(
        settings=_settings(_Host(), production_mode=production_mode),
        document_store=document_store,
        production_mode=False,
    )

    assert type(store) is (expected or type(None))


def test_supplied_outcome_store_is_the_one_the_host_writes() -> None:
    supplied = InMemoryExecutionTerminalOutcomeByExecutionIdStore()
    store = resolve_host_execution_outcome_store(
        settings=_settings(_Host(), execution_outcome_read_port=supplied),
        document_store=None,
        production_mode=True,
    )

    assert store is supplied
