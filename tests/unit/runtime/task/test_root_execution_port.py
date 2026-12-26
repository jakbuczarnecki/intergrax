# © Artur Czarnecki. All rights reserved.

"""AHS-XP-01: Execution-owned root execution port and the ADAS adapter bound to it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    CanonicalAdasRootExecutionAdapter,
    build_production_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.task.root_execution_port import (
    CONFIGURATION_DIGEST_METADATA_KEY,
    CONFIGURATION_METADATA_KEY,
    STAGE_ADMISSION,
    STAGE_EXECUTION,
    STAGE_SANDBOX,
    CanonicalRootExecutionPort,
    RootExecutionRequest,
    RootExecutionSandboxError,
    create_production_root_execution_port,
    effective_configuration_digest,
    is_production_root_execution_port,
    register_production_runner_factory,
)
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_contract import (
    TaskIsolationSummary,
    TaskResultSummary,
)
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import accept_seam_ports, seam_root_execution_port


class _HostBelowRunner:
    """Test double for the host execution below the canonical runner."""

    def __init__(
        self,
        *,
        state: TaskState = TaskState.COMPLETED,
        sandbox: bool = True,
        raises: Exception | None = None,
    ) -> None:
        self.state = state
        self.sandbox = sandbox
        self.raises = raises
        self.tasks: list[Task] = []

    async def execute(self, task: Task, *, run_id: Any = None, attempt_id: Any = None, **_: Any) -> TaskResult:
        self.tasks.append(task)
        if self.raises is not None:
            raise self.raises
        return TaskResult(
            task_id=task.task_id,
            run_id=run_id,
            state=self.state,
            answer="arm answer",
            summary=TaskResultSummary(
                isolation=TaskIsolationSummary(sandbox_session_id="sbx-1" if self.sandbox else None),
            ),
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


class _RecordingRunner(UnifiedTaskRunner):
    calls: list[tuple[str, RunBudget]] = []
    configurations: list[dict[str, Any]] = []

    def __init__(
        self,
        host: _HostBelowRunner,
        budget: RunBudget,
        configuration: dict[str, Any],
        *,
        applies: bool = True,
    ) -> None:
        super().__init__(host)
        self._budget = budget
        self._configuration = configuration
        self._applies = applies
        _RecordingRunner.configurations.append(configuration)

    @property
    def applied_configuration(self) -> dict[str, Any]:
        return dict(self._configuration) if self._applies else {}

    async def run_task(self, task: Task, **kwargs: Any) -> TaskResult:
        _RecordingRunner.calls.append((task.task_id, self._budget))
        return await super().run_task(task, **kwargs)


class _Factory:
    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes", "k"})

    def __init__(self, host: _HostBelowRunner, *, applies: bool = True) -> None:
        self._host = host
        self._applies = applies

    def __call__(self, budget: RunBudget, configuration: dict[str, Any]) -> _RecordingRunner:
        return _RecordingRunner(self._host, budget, configuration, applies=self._applies)


def _port(host: _HostBelowRunner, *, applies: bool = True) -> CanonicalRootExecutionPort:
    return seam_root_execution_port(_Factory(host, applies=applies))


def _adas_request(strategy: MergeStrategy, label: str, parallel: int | None = None) -> AdasRootExecutionRequest:
    return AdasRootExecutionRequest(
        tenant_id="tenant-a",
        workspace_id="ws-a",
        task_input="solve it",
        merge_strategy=strategy,
        search_run_id="search-1",
        objective_id="obj-1",
        label=label,
        admitted_run_budget=RunBudget(max_total_tokens=5_000),
        max_parallel_nodes=parallel,
    )


@pytest.fixture(autouse=True)
def _reset_calls() -> None:
    _RecordingRunner.calls = []
    _RecordingRunner.configurations = []


@pytest.mark.asyncio
async def test_baseline_and_candidate_run_through_canonical_runner_and_port() -> None:
    host = _HostBelowRunner()
    bridge = build_production_experiment_bridge(_port(host), agent_id="agent-1", user_id="user-1")
    baseline = await bridge.run_configuration_arm(_adas_request(MergeStrategy.LAST_WINS, "baseline"))
    candidate = await bridge.run_configuration_arm(_adas_request(MergeStrategy.CONCAT, "candidate"))
    assert baseline.succeeded and candidate.succeeded
    assert baseline.final_response == candidate.final_response == "arm answer"
    # Both arms went through UnifiedTaskRunner.run_task and the host below it, with the admitted budget.
    assert len(_RecordingRunner.calls) == 2
    assert all(budget == RunBudget(max_total_tokens=5_000) for _, budget in _RecordingRunner.calls)
    assert len(host.tasks) == 2
    assert host.tasks[0].options.isolation.sandbox is True
    assert baseline.execution_id != candidate.execution_id


@pytest.mark.asyncio
async def test_different_configurations_reach_the_runner_and_the_applied_difference_is_observable() -> None:
    host = _HostBelowRunner()
    bridge = build_production_experiment_bridge(_port(host), agent_id="agent-1", user_id="user-1")
    baseline = await bridge.run_configuration_arm(_adas_request(MergeStrategy.LAST_WINS, "baseline", parallel=None))
    candidate = await bridge.run_configuration_arm(_adas_request(MergeStrategy.CONCAT, "candidate", parallel=3))
    assert baseline.succeeded and candidate.succeeded
    # The runner factory received each arm's configuration; the host below the runner sees it on the task.
    assert _RecordingRunner.configurations == [
        {"merge_strategy": "last_wins"},
        {"merge_strategy": "concat", "max_parallel_nodes": 3},
    ]
    assert [t.metadata[CONFIGURATION_METADATA_KEY] for t in host.tasks] == _RecordingRunner.configurations
    # What the outcome reports is what the runner attested it applied.
    assert (baseline.effective_merge_strategy, baseline.effective_max_parallel_nodes) == (MergeStrategy.LAST_WINS, None)
    assert (candidate.effective_merge_strategy, candidate.effective_max_parallel_nodes) == (MergeStrategy.CONCAT, 3)


@pytest.mark.asyncio
async def test_runner_that_does_not_attest_the_configuration_fails_the_arm() -> None:
    host = _HostBelowRunner()
    bridge = build_production_experiment_bridge(_port(host, applies=False), agent_id="a", user_id="u")
    outcome = await bridge.run_configuration_arm(_adas_request(MergeStrategy.CONCAT, "candidate"))
    assert not outcome.succeeded and outcome.final_response == ""
    assert "configuration_not_applied" in (outcome.failure_reason or "")


@pytest.mark.asyncio
async def test_unsupported_configuration_field_is_refused_without_dispatch() -> None:
    host = _HostBelowRunner()
    port = _port(host)
    refused = await port.execute(replace(_root_request(), effective_configuration={"unknown_field": 1}))
    assert not refused.succeeded and not refused.dispatched
    assert (refused.failure_stage, refused.failure_reason) == (
        STAGE_ADMISSION,
        "configuration_unsupported:unknown_field",
    )
    assert host.tasks == [] and _RecordingRunner.configurations == []
    # A factory declaring no supported fields refuses every configuration field.
    bare = CanonicalRootExecutionPort(lambda budget, configuration: _RecordingRunner(host, budget, configuration))
    assert (await bare.execute(_root_request())).failure_reason == "configuration_unsupported:k"


@pytest.fixture(autouse=True)
def _seam(monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)


def test_foreign_factory_registration_is_refused_and_never_yields_a_production_port() -> None:
    host = _HostBelowRunner()
    foreign = _Factory(host)
    with pytest.raises(PermissionError):
        register_production_runner_factory(foreign)
    with pytest.raises(TypeError):
        create_production_root_execution_port(foreign)
    assert not is_production_root_execution_port(_port(host))  # the test seam is never production


def test_production_guard_accepts_only_owner_minted_ports() -> None:
    host = _HostBelowRunner()
    unregistered = _Factory(host)
    with pytest.raises(TypeError):
        create_production_root_execution_port(unregistered)
    # An owner-class instance built directly, and a subclass of it, are not production ports.
    direct = CanonicalRootExecutionPort(unregistered)

    class Subclass(CanonicalRootExecutionPort):
        pass

    for imposter in (direct, Subclass(unregistered)):
        with pytest.raises(TypeError):
            CanonicalAdasRootExecutionAdapter(imposter, agent_id="a", user_id="u")
        with pytest.raises(TypeError):
            AdasProductionExecution(imposter, agent_id="a", user_id="u")
    CanonicalAdasRootExecutionAdapter(_port(host), agent_id="a", user_id="u")


def test_adapter_refuses_a_test_owned_port() -> None:
    class TestOwnedPort:
        async def execute(self, request: RootExecutionRequest) -> None:
            raise AssertionError("must never be called")

    with pytest.raises(TypeError):
        CanonicalAdasRootExecutionAdapter(TestOwnedPort(), agent_id="a", user_id="u")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_production_experiment_bridge(TestOwnedPort(), agent_id="a", user_id="u")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_configuration_digest_is_part_of_identity_and_differs_between_arms() -> None:
    host = _HostBelowRunner()
    port = _port(host)
    base = RootExecutionRequest(
        tenant_id="t",
        user_id="u",
        agent_id="a",
        message="m",
        effective_configuration={"merge_strategy": "last_wins"},
        run_budget=RunBudget(max_total_tokens=100),
    )
    other = replace(base, effective_configuration={"merge_strategy": "concat"})
    first = await port.execute(base)
    second = await port.execute(other)
    again = await port.execute(base)
    assert first.identity.configuration_digest != second.identity.configuration_digest
    assert first.identity.configuration_digest == again.identity.configuration_digest
    assert first.identity.configuration_digest == effective_configuration_digest(base.effective_configuration)
    for outcome in (first, second, again):
        assert outcome.identity.binding_holds()
    # The run id itself carries the binding, not only task metadata.
    assert first.identity.run_id != again.identity.run_id
    assert host.tasks[0].metadata[CONFIGURATION_DIGEST_METADATA_KEY] == first.identity.configuration_digest
    forged = replace(first.identity, configuration_digest=second.identity.configuration_digest)
    assert not forged.binding_holds()


@pytest.mark.asyncio
async def test_refused_admission_fails_the_arm_without_dispatch() -> None:
    host = _HostBelowRunner()
    bridge = build_production_experiment_bridge(_port(host), agent_id="agent-1", user_id="user-1")
    request = replace(_adas_request(MergeStrategy.CONCAT, "candidate"), admitted_run_budget=RunBudget())
    outcome = await bridge.run_configuration_arm(request)
    assert not outcome.succeeded
    assert outcome.failure_reason == f"{STAGE_ADMISSION}:run_budget_unbounded"
    assert outcome.execution_id == ""
    assert outcome.final_response == ""
    assert host.tasks == [] and _RecordingRunner.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("bound_tenant", "admitted"), [("tenant-a", True), ("tenant-b", False)])
async def test_a_request_of_another_tenant_than_the_bound_governance_identity_is_refused(
    bound_tenant: str, admitted: bool
) -> None:
    host = _HostBelowRunner()
    request = RootExecutionRequest(
        tenant_id="tenant-a",
        user_id="user-1",
        agent_id="agent-1",
        message="m",
        effective_configuration={"merge_strategy": "concat"},
        run_budget=RunBudget(max_total_tokens=100),
    )
    token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id=bound_tenant, workspace_id="ws-a", principal_id="user-1")
    )
    try:
        outcome = await _port(host).execute(request)
    finally:
        reset_active_execution_governance_identity(token)

    assert outcome.succeeded is admitted
    assert outcome.dispatched is admitted
    assert bool(host.tasks) is admitted
    if not admitted:
        assert (outcome.failure_stage, outcome.failure_reason) == (STAGE_ADMISSION, "tenant_mismatch")
        assert outcome.tokens == 0


@pytest.mark.asyncio
async def test_sandbox_failure_ends_the_arm_failed_with_references() -> None:
    port = _port(_HostBelowRunner(raises=RootExecutionSandboxError("boom with secret")))
    outcome = await port.execute(_root_request())
    assert not outcome.succeeded and outcome.dispatched
    assert outcome.failure_stage == STAGE_SANDBOX
    assert outcome.failure_reason == "RootExecutionSandboxError"  # type only, never the message
    assert f"run:{outcome.identity.run_id}" in outcome.evidence_refs
    assert f"task:{outcome.identity.task_id}" in outcome.evidence_refs


@pytest.mark.asyncio
async def test_missing_sandbox_evidence_fails_closed_and_failed_state_is_not_success() -> None:
    no_sandbox = await _port(_HostBelowRunner(sandbox=False)).execute(_root_request())
    assert not no_sandbox.succeeded
    assert (no_sandbox.failure_stage, no_sandbox.failure_reason) == (STAGE_SANDBOX, "sandbox_evidence_missing")
    failed = await _port(_HostBelowRunner(state=TaskState.FAILED)).execute(_root_request())
    assert not failed.succeeded and failed.answer == ""
    assert (failed.failure_stage, failed.failure_reason) == (STAGE_EXECUTION, "state_failed")
    crashed = await _port(_HostBelowRunner(raises=RuntimeError("x"))).execute(_root_request())
    assert not crashed.succeeded and crashed.failure_reason == "RuntimeError"


@pytest.mark.asyncio
async def test_adapter_failure_outcome_keeps_stage_and_dispatch_truth_through_the_bridge() -> None:
    host = _HostBelowRunner(raises=RootExecutionSandboxError("x"))
    bridge = build_production_experiment_bridge(_port(host), agent_id="agent-1", user_id="user-1")
    outcome = await bridge.run_configuration_arm(_adas_request(MergeStrategy.CONCAT, "candidate"))
    assert isinstance(outcome, AdasRootExecutionOutcome)
    assert not outcome.succeeded
    assert outcome.failure_reason == f"{STAGE_SANDBOX}:RootExecutionSandboxError"
    assert outcome.execution_id.startswith("exec_")  # dispatched, so it can be reconciled


def test_execution_port_module_does_not_import_adas() -> None:
    from pathlib import Path

    source = Path("intergrax/runtime/task/root_execution_port.py").read_text(encoding="utf-8")
    assert "agent_design_search" not in source
    assert "adaptive" not in source


def _root_request() -> RootExecutionRequest:
    return RootExecutionRequest(
        tenant_id="t",
        user_id="u",
        agent_id="a",
        message="m",
        effective_configuration={"k": 1},
        run_budget=RunBudget(max_total_tokens=100),
    )


@pytest.mark.asyncio
async def test_attempt_id_comes_from_the_identity_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.contracts.execution_identity import mint_attempt_id
    from intergrax.runtime.execution import identity_authority

    sentinel = mint_attempt_id()
    monkeypatch.setattr(
        identity_authority.default_execution_identity_authority,
        "mint_attempt_identity",
        lambda: sentinel,
        raising=False,
    )
    port = CanonicalRootExecutionPort(lambda _budget, _configuration: None)  # type: ignore[arg-type,return-value]
    outcome = await port.execute(
        RootExecutionRequest(
            tenant_id="",
            user_id="u",
            agent_id="a",
            message="m",
            effective_configuration={"k": 1},
            run_budget=RunBudget(max_total_tokens=10),
        )
    )
    assert outcome.identity.attempt_id == sentinel
