# © Artur Czarnecki. All rights reserved.

"""IIS-W2-06: the shared goal consumer contract keeps unknown facts unknown."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from intergrax.applications._shared.harness_host_runtime import consume_goal
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.goal_consumption import GoalConsumptionRequest, GoalConsumptionStatus
from intergrax.contracts.task_metadata_keys import TaskResultMetadataKey
from intergrax.runtime.task.task import Task, TaskResult
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from intergrax.runtime.task.task_state import TaskState
from testing_support.builder import canonical_run_id_for_tests

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id="tenant-a",
        revision=1,
        parent=None,
        objective="report",
        success_criteria=(
            GoalSuccessCriterion(
                criterion_id=GoalCriterionId("report"),
                statement="report exists",
                mandatory=True,
                verification_stage_kind=VerificationStageKind("domain"),
                verification_ref="check:report",
                evidence_expectation="artifact",
            ),
        ),
        constraints=(),
        scope_refs=(),
        input_refs=(),
        budget_ref="budget:1",
        policy_refs=(),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


class _Execution:
    def __init__(self, metadata: dict[str, object]) -> None:
        self.metadata = metadata
        self.tasks: list[Task] = []

    async def execute(self, task: Task) -> TaskResult:
        self.tasks.append(task)
        return TaskResult(
            task_id=task.task_id,
            run_id=canonical_run_id_for_tests("w2-06"),
            state=TaskState.FAILED,
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
            metadata=dict(self.metadata),
        )


@pytest.mark.asyncio
async def test_request_becomes_one_goal_bound_task_and_refusal_is_typed() -> None:
    goal = _goal()
    execution = _Execution(
        {
            "goal_admission_refusal": "accepted_goal_unavailable",
            TaskResultMetadataKey.APPLICATION_RUN_SUMMARY: {"total_tokens": 0},
        }
    )

    result = await consume_goal(
        execution,
        GoalConsumptionRequest(goal=goal, message="do it", user_id="user-1", workspace_id="ws-1"),
    )

    (task,) = execution.tasks
    assert task.accepted_goal_ref == goal.revision_ref
    assert task.metadata["workspace_id"] == "ws-1"
    assert result.status is GoalConsumptionStatus.REFUSED
    assert result.refusal_reason == "accepted_goal_unavailable"
    assert result.cost.total_tokens is None
    assert result.plan_id is None
