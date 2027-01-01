# © Artur Czarnecki. All rights reserved.

"""IIS-W6-02: recovery strategy selection over existing owners."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from intergrax.applications._shared.recovery_contract_wiring import (
    HostRecoveryCompositionError,
    HostRecoverySettings,
    compose_host_recovery,
)
from intergrax.contracts.accepted_goal import GoalRevisionRef, mint_accepted_goal_id
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.autonomous_work.obstacle_recovery import RecoveryStrategy
from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationIdentity,
    ExecutionContinuationLifecycleState,
    PendingExecutionContinuation,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    peek_active_execution_identity,
    require_active_execution_id,
    reset_active_execution_identity,
)
from intergrax.contracts.execution_lineage import build_execution_lineage_attempt_scope
from intergrax.contracts.execution_retry import (
    ExecutionFailureKind,
    ExecutionRetryEligibilityRequest,
    ObstacleClass,
)
from intergrax.contracts.governed_continuation_correlation import ContinuationReason
from intergrax.contracts.progress_verdict import NonProgressKind, ProgressAction, ProgressVerdict
from intergrax.contracts.resilience_policy import FailureClass
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.active_execution_continuation_store import (
    bind_active_execution_continuation_state_store,
    reset_active_execution_continuation_state_store,
)
from intergrax.runtime.execution.attempt_lifecycle.persistence import InMemoryAttemptLifecycleStore
from intergrax.runtime.execution.attempt_lifecycle.service import AttemptLifecycleService
from intergrax.runtime.execution.authority.goal_binding import bind_root_goal_binding, reset_goal_binding
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.execution.budget.models import (
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetError,
    ExecutionBudgetReservationError,
)
from intergrax.runtime.execution.continuation.durable_serialized_seal_store import (
    open_serialized_seal_execution_continuation_state_store,
)
from intergrax.runtime.execution.lineage.active_lineage import require_active_execution_lineage
from intergrax.runtime.execution.lineage.persistence import InMemoryExecutionLineagePersistence
from intergrax.runtime.execution.lineage.root_activation import (
    activate_root_execution_lineage,
    deactivate_root_execution_lineage,
)
from intergrax.runtime.execution.reliability.default_failure_classifier import resolve_obstacle
from intergrax.runtime.execution.retry import service
from intergrax.runtime.execution.retry.service import (
    ExecutionAttemptRetryService,
    classify_retry_failure,
    select_execution_recovery,
)
from intergrax.runtime.execution.strategy_router import StrategyExecutionRouter
from intergrax.runtime.human.pause import CONTROLLED_STOP_REASON_KEY
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.retry.coordinator import RetryCoordinator
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_state import ControlledStopReason, TaskState
from testing_support.root_execution import handle_task_in_root_execution

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit


def _request(*, attempt: int = 1, **facts) -> ExecutionRetryEligibilityRequest:
    facts.setdefault("failure_class", FailureClass.RUNTIME_ERROR)
    return ExecutionRetryEligibilityRequest(
        classification=classify_retry_failure(reason="test", **facts),
        attempt_number=attempt,
        max_attempts=3,
    )


def _coordinator() -> RetryCoordinator:
    return RetryCoordinator(max_run_retries=2, retry_run_on=frozenset({RuntimeErrorCode.VALIDATION_ERROR}))


def test_permitted_recoverable_failure_is_retried() -> None:
    selection = select_execution_recovery(_request())

    assert selection.chosen is RecoveryStrategy.RETRY
    assert RecoveryStrategy.RETRY not in {strategy for strategy, _ in selection.refused}
    assert _coordinator().should_retry_run(attempt=0, error_code=RuntimeErrorCode.VALIDATION_ERROR)


@pytest.mark.parametrize("idempotent", [False, True])
def test_unknown_effect_reconciles_first(idempotent: bool) -> None:
    request = _request(has_unknown_side_effect=True)
    request = ExecutionRetryEligibilityRequest(
        classification=request.classification,
        attempt_number=1,
        max_attempts=3,
        side_effect_idempotency_guaranteed=idempotent,
    )

    selection = select_execution_recovery(request)

    assert selection.chosen is RecoveryStrategy.WAIT
    assert selection.obstacle is not None
    assert selection.obstacle.obstacle_class is ObstacleClass.UNCERTAIN_EXTERNAL_EFFECT


def test_denial_stays_denied_for_every_alternative() -> None:
    selection = select_execution_recovery(_request(policy_blocked=True))

    assert selection.classification.kind is ExecutionFailureKind.GOVERNANCE_DENIED
    assert selection.chosen is RecoveryStrategy.STOP
    assert all("denied" in reason for _, reason in selection.refused)


def test_identical_failure_is_not_retried() -> None:
    selection = _coordinator().select_run_recovery(
        attempt=1,
        error_code=RuntimeErrorCode.VALIDATION_ERROR,
        failure="node-a:bad",
        previous_failure="node-a:bad",
    )

    assert selection.chosen is RecoveryStrategy.REPLAN


def test_exhausted_budget_is_a_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "_exhausted_budget_dimensions", lambda: ("max_llm_calls",))

    selection = select_execution_recovery(_request())

    assert selection.chosen is RecoveryStrategy.STOP
    assert "exhausted_budget=max_llm_calls" in selection.evidence


@pytest.mark.parametrize("kind", list(NonProgressKind))
def test_stall_verdict_is_a_stall_obstacle_and_follows_its_action(kind: NonProgressKind) -> None:
    assert resolve_obstacle(kind).obstacle_class is ObstacleClass.STALLED_WORKFLOW
    for action, chosen in (
        (ProgressAction.ALTERNATIVE, RecoveryStrategy.REPLAN),
        (ProgressAction.STOP, RecoveryStrategy.STOP),
    ):
        verdict = ProgressVerdict(action=action, planning=None, kind=kind, reason="non_progress")
        assert select_execution_recovery(_request(), progress=verdict).chosen is chosen


def test_unconfigured_recovery_composes_nothing() -> None:
    assert compose_host_recovery(None, tenant_id="t") is None
    assert compose_host_recovery(HostRecoverySettings(), tenant_id="t") is None


@pytest.mark.parametrize(
    "settings",
    [HostRecoverySettings(admission_policies={}), HostRecoverySettings(recovery_plugin_id="p")],
)
def test_configured_but_unusable_recovery_is_refused(settings: HostRecoverySettings) -> None:
    with pytest.raises(HostRecoveryCompositionError):
        compose_host_recovery(settings, tenant_id="t")


def _echo_loop() -> tuple[NexusLoop, Task]:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    loop = NexusLoop(registry, retry_policy=RetryPolicy(max_retries=0), max_run_retries=1, production_mode=False)
    task = Task(
        tenant_id="t1",
        user_id="u1",
        message="hello",
        metadata={"workspace_id": "ws-test"},
        context=TaskContext(capability="echo.basic"),
    )
    return loop, task


def _record_steps(
    monkeypatch: pytest.MonkeyPatch, outcomes: list[AgentExecutionStatus], used_tools: list[str]
) -> list[tuple[str, str]]:
    """Return ``(attempt, execution)`` of every step the router runs, ending each as ``outcomes`` says."""
    steps: list[tuple[str, str]] = []

    async def execute(self: StrategyExecutionRouter, request: object) -> object:
        identity = peek_active_execution_identity()
        assert identity is not None
        steps.append((identity[1], require_active_execution_id()))
        status = outcomes[min(len(steps), len(outcomes)) - 1]
        return SimpleNamespace(
            output=AgentExecutionResult(
                agent_id=request.input.agent_id,  # type: ignore[attr-defined]
                run_id=identity[0],
                status=status,
                summary="hello",
                errors=["boom"] if status is AgentExecutionStatus.FAILED else [],
                used_tools=list(used_tools),
            )
        )

    monkeypatch.setattr(StrategyExecutionRouter, "execute", execute)
    return steps


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("used_tools", "expected_steps"),
    [(["payments.transfer"], 1), ([], 2)],
    ids=["unsettled_effect", "no_effect"],
)
async def test_run_retry_never_repeats_a_step_whose_effect_may_have_happened(
    monkeypatch: pytest.MonkeyPatch, used_tools: list[str], expected_steps: int
) -> None:
    steps = _record_steps(monkeypatch, [AgentExecutionStatus.FAILED], used_tools)
    loop, task = _echo_loop()

    result = await handle_task_in_root_execution(loop, task)

    assert result.state is TaskState.FAILED
    assert len(steps) == expected_steps
    stopped = task.metadata.get(CONTROLLED_STOP_REASON_KEY) == ControlledStopReason.AWAITING_RECONCILIATION.value
    assert stopped is bool(used_tools)


@pytest.mark.asyncio
async def test_run_retry_runs_in_the_new_attempt_under_its_own_root_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcomes = [AgentExecutionStatus.FAILED, AgentExecutionStatus.COMPLETED]
    steps = _record_steps(monkeypatch, outcomes, [])
    loop, task = _echo_loop()

    result = await handle_task_in_root_execution(loop, task)

    assert result.state is TaskState.COMPLETED
    (first_attempt, first_execution), (second_attempt, second_execution) = steps
    assert second_attempt != first_attempt
    assert second_execution != first_execution


@pytest.mark.parametrize("bound_to", ["root", "goal", "child", "paused"])
def test_retry_transition_opens_lineage_and_budget_of_the_new_attempt(bound_to: str, tmp_path: Path) -> None:
    tenant_id, task_id, run_id, first_attempt = "t1", mint_task_id(), mint_run_id(), mint_attempt_id()
    first_root = mint_execution_id()
    lifecycle = AttemptLifecycleService(InMemoryAttemptLifecycleStore())
    lifecycle.record_initial_attempt(tenant_id=tenant_id, run_id=run_id, attempt_id=first_attempt)
    lineage = InMemoryExecutionLineagePersistence()
    ledger = create_execution_budget_ledger(RunBudget(max_tool_calls=1))
    identity_token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=first_attempt,
        execution_id=first_root,
        parent_execution_id=mint_execution_id() if bound_to == "child" else None,
        task_id=task_id,
    )
    budget_token = bind_root_execution_budget(execution_id=first_root, ledger=ledger)
    goal_ref = GoalRevisionRef(goal_id=mint_accepted_goal_id(), revision=1, digest="sha256:" + "a" * 64)
    goal_token = bind_root_goal_binding(goal_ref if bound_to == "goal" else None, execution_id=first_root)
    continuations = open_serialized_seal_execution_continuation_state_store(
        tmp_path / "continuations.json", missing_file_policy="empty"
    )
    if bound_to == "paused":
        assert continuations.begin_current_episode_if_predecessor_allows(
            PendingExecutionContinuation(
                continuation_id="cont_retry",
                identity=ExecutionContinuationIdentity(
                    task_id=task_id, run_id=run_id, attempt_id=first_attempt, execution_id=first_root
                ),
                lifecycle_state=ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN,
                revision=1,
                reason=ContinuationReason.SECURITY,
                pause_id="pause",
                human_request_id="hr",
            )
        )
    continuation_token = bind_active_execution_continuation_state_store(continuations)
    first_scope = build_execution_lineage_attempt_scope(
        tenant_id=tenant_id, task_id=task_id, run_id=run_id, attempt_id=first_attempt
    )
    _, lineage_token, degradation_token = activate_root_execution_lineage(
        persistence=lineage, scope=first_scope, root_execution_id=first_root
    )
    lineage.admit_root(first_scope, first_root, first_root, graph_node_id=None)
    try:
        transition = ExecutionAttemptRetryService(lifecycle, lineage_persistence=lineage).transition_for_retry(
            tenant_id=tenant_id,
            task_id=task_id,
            run_id=run_id,
            expected_attempt_id=first_attempt,
            request=_request(failure_class=FailureClass.QUALITY_ERROR),
        )
        if bound_to != "root":
            # Goal binding, parent edge and a pending pause name the old root: no attempt is opened.
            assert transition is None
            assert lifecycle.get_active_attempt_id(tenant_id=tenant_id, run_id=run_id) == first_attempt
            return
        assert transition is not None
        new_root = require_active_execution_id()
        assert new_root != first_root
        state = require_active_execution_lineage()
        assert state.segment_root_execution_id == new_root
        assert state.scope.attempt_id == transition.active_attempt_id
        assert [item.execution_id for item in lineage.list_admissions_for_attempt(state.scope, 10).admissions] == [
            new_root
        ]
        # One run budget: what the new attempt spends counts for the run and for the root still held.
        ledger.consume_budget(new_root, BudgetUsageTotals(tool_calls=1))
        with pytest.raises(ExecutionBudgetError, match="exceeds effective grant"):
            ledger.consume_budget(first_root, BudgetUsageTotals(tool_calls=1))
        ledger.close_execution(first_root)
        with pytest.raises(ExecutionBudgetReservationError):
            ledger.grant_child_budget(
                execution_id=mint_execution_id(),
                parent_execution_id=new_root,
                decision=ChildBudgetAllocationDecision(mode=ExecutionBudgetAllocationMode.SHARED),
            )
    finally:
        reset_active_execution_continuation_state_store(continuation_token)
        continuations.close()
        deactivate_root_execution_lineage(lineage_token, degradation_token)
        reset_goal_binding(goal_token)
        reset_active_execution_budget(budget_token)
        reset_active_execution_identity(identity_token)
