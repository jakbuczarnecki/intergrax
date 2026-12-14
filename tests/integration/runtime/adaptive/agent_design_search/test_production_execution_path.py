# © Artur Czarnecki. All rights reserved.

"""AHS-XP-01: ADAS search runs through the Execution-owned port by default (V-XP, V-PROD)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import AggregateResourceLimits
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import AgentStaticGate
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.task.root_execution_port import (
    CanonicalRootExecutionPort,
    RootExecutionRequest,
)
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_contract import TaskIsolationSummary, TaskResultSummary
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import lab_admission, lab_evaluator
from tests.unit.runtime.adaptive.agent_design_search.root_port_seam import accept_seam_ports, seam_root_execution_port
from tests.unit.runtime.adaptive.agent_design_search.test_search_controller import (
    AdasLabBudgetLedger,
    AppendRecordingArchive,
    sample_w1_objective,
    seed_baseline_profile,
)


class _Host:
    def __init__(self) -> None:
        self.tasks: list[Task] = []

    async def execute(self, task: Task, *, run_id=None, attempt_id=None, **_) -> TaskResult:  # noqa: ANN001, ANN003
        self.tasks.append(task)
        return TaskResult(
            task_id=task.task_id,
            run_id=run_id,
            state=TaskState.COMPLETED,
            answer="ADAS_MARKER_A ADAS_MARKER_B",
            summary=TaskResultSummary(isolation=TaskIsolationSummary(sandbox_session_id="sbx")),
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )


class _Refusing:
    def refusal(self, request: RootExecutionRequest) -> str | None:
        return "owner_refused"


def _controller(**execution: object) -> tuple[AgentDesignSearchController, object]:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=datetime.now(UTC) + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=AppendRecordingArchive(),
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        evaluator=lab_evaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
        **execution,  # type: ignore[arg-type]
    )
    return controller, objective


class _AppliedRunner(UnifiedTaskRunner):
    def __init__(self, host: _Host, configuration: dict) -> None:  # type: ignore[type-arg]
        super().__init__(host)  # type: ignore[arg-type]
        self.applied_configuration = dict(configuration)


class _Factory:
    supported_configuration_fields = frozenset({"merge_strategy", "max_parallel_nodes"})

    def __init__(self, host: _Host) -> None:
        self._host = host

    def __call__(self, _budget: object, configuration: dict) -> _AppliedRunner:  # type: ignore[type-arg]
        return _AppliedRunner(self._host, configuration)


@pytest.fixture(autouse=True)
def _seam(monkeypatch: pytest.MonkeyPatch) -> None:
    accept_seam_ports(monkeypatch)


def _port(host: _Host, **kwargs: object) -> CanonicalRootExecutionPort:
    return seam_root_execution_port(_Factory(host), **kwargs)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_search_runs_baseline_and_candidate_through_the_seam_port_not_production() -> None:
    host = _Host()
    controller, objective = _controller(
        production_execution=AdasProductionExecution(_port(host), agent_id="agent-1", user_id="user-1"),
    )
    result = await controller.run(objective)
    assert result.status == "completed"
    assert len(host.tasks) == 2  # baseline and candidate, each a real canonical task execution
    assert result.baseline_execution_ref and result.baseline_execution_ref.startswith("exec_")
    assert result.candidate_execution_ref and result.candidate_execution_ref != result.baseline_execution_ref


@pytest.mark.asyncio
async def test_owner_refusal_fails_closed_without_any_execution() -> None:
    host = _Host()
    controller, objective = _controller(
        production_execution=AdasProductionExecution(
            _port(host, admission=_Refusing()), agent_id="agent-1", user_id="user-1"
        ),
    )
    result = await controller.run(objective)
    assert result.status != "completed"
    assert host.tasks == []
    assert result.baseline_execution_ref is None


def test_no_execution_path_and_test_owned_port_are_refused() -> None:
    with pytest.raises(ValueError):
        _controller()
    with pytest.raises(TypeError):
        AdasProductionExecution(object(), agent_id="a", user_id="u")  # type: ignore[arg-type]
