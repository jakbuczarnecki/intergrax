# © Artur Czarnecki. All rights reserved.
"""IIS-W2-05: the accepted goal survives a restart on the existing task checkpoint store."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    GoalChange,
    GoalSuccessCriterion,
    StaleGoalRevisionError,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id, mint_run_id
from intergrax.runtime.long_running.checkpoint_builder import (
    apply_runtime_checkpoint_to_graph,
    apply_runtime_checkpoint_to_task,
    build_runtime_checkpoint,
    build_task_checkpoint,
)
from intergrax.runtime.long_running.checkpoint_resume_validation import (
    CheckpointResumeEligibility,
    evaluate_checkpoint_resume_materialization,
)
from intergrax.runtime.long_running.coordinator import LongRunningCoordinator
from intergrax.runtime.long_running.execution_tree_checkpoint import (
    ExecutionPriorOutput,
    ExecutionTreeRecorder,
    minimal_runtime_checkpoint,
)
from intergrax.runtime.long_running.goal_checkpoint import (
    CheckpointAcceptedGoalSource,
    CriterionResultRecord,
    GoalCheckpointRefusal,
    GoalCheckpointRefusedError,
    read_goal_checkpoint,
    record_accepted_goal,
    record_goal_progress,
    resume_goal_from_checkpoint,
    revise_checkpointed_goal,
)
from intergrax.runtime.long_running.models import TaskCheckpoint
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import TaskState

_TENANT = "tenant-a"
_A = "crit-a"
_B = "crit-b"


def _goal() -> AcceptedGoal:
    return AcceptedGoal(
        goal_id=mint_accepted_goal_id(),
        tenant_id=_TENANT,
        revision=1,
        parent=None,
        objective="produce the report",
        success_criteria=tuple(
            GoalSuccessCriterion(
                criterion_id=key,
                statement=f"{key} holds",
                mandatory=True,
                verification_stage_kind=VerificationStageKind("domain"),
                verification_ref=f"check:{key}",
                evidence_expectation=f"evidence of {key}",
            )
            for key in (_A, _B)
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


def _change(goal: AcceptedGoal, *, expected_revision: int = 1) -> GoalChange:
    return GoalChange(
        goal_id=goal.goal_id,
        tenant_id=_TENANT,
        expected_revision=expected_revision,
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 1, 2, tzinfo=UTC),
        objective="produce the shorter report",
    )


def _paused(store: SQLiteTaskCheckpointStore, task: Task) -> TaskCheckpoint:
    runtime = minimal_runtime_checkpoint(
        task_id=task.task_id,
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        root_execution_id=mint_execution_id(),
    )
    return store.save(build_task_checkpoint(task, runtime=runtime))


def _task(goal: AcceptedGoal | None) -> Task:
    return Task(
        tenant_id=_TENANT,
        user_id="user-1",
        state=TaskState.WAITING_FOR_HUMAN,
        accepted_goal_ref=None if goal is None else goal.revision_ref,
    )


def _latest(store: SQLiteTaskCheckpointStore, task: Task) -> TaskCheckpoint:
    latest = store.get_latest(task.task_id, _TENANT)
    assert latest is not None
    return latest


def _result(key: str, status: str = "satisfied") -> CriterionResultRecord:
    return CriterionResultRecord(
        criterion_id=key,
        verification_ref=f"check:{key}",
        status=status,
        evidence_refs=(f"decision-{key}@1",),
    )


def _materialize(checkpoint: TaskCheckpoint) -> CheckpointResumeEligibility:
    return evaluate_checkpoint_resume_materialization(
        checkpoint,
        target_task_id=checkpoint.task_id,
        target_tenant_id=_TENANT,
    ).eligibility


@pytest.mark.unit
def test_restart_restores_goal_and_skips_verified_criteria(tmp_path: Path) -> None:
    db = tmp_path / "checkpoints.db"
    store = SQLiteTaskCheckpointStore(db_path=db)
    goal = _goal()
    task = _task(goal)
    _paused(store, task)
    execution_id = mint_execution_id()
    record_accepted_goal(store, tenant_id=_TENANT, task_id=task.task_id, goal=goal, execution_id=execution_id)
    record_goal_progress(
        store,
        tenant_id=_TENANT,
        task_id=task.task_id,
        goal_ref=goal.revision_ref,
        results=(_result(_A), _result(_B, "unknown")),
        plan_id="plan-1",
        plan_revision=2,
    )

    restarted = SQLiteTaskCheckpointStore(db_path=db)
    checkpoint = _latest(restarted, task)
    resumed = resume_goal_from_checkpoint(
        checkpoint, tenant_id=_TENANT, task_id=task.task_id, expected_ref=goal.revision_ref
    )

    assert resumed is not None
    assert resumed.goal == goal
    assert resumed.execution_id == execution_id
    assert (resumed.plan_id, resumed.plan_revision) == ("plan-1", 2)
    assert [item.criterion_id for item in resumed.verified] == [_A]
    assert resumed.pending_criterion_ids == (_B,)
    assert _materialize(checkpoint) is CheckpointResumeEligibility.ALLOW_RESUME


@pytest.mark.unit
def test_revision_is_compare_and_set_and_drops_older_results(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.db")
    goal = _goal()
    task = _task(goal)
    _paused(store, task)
    record_accepted_goal(store, tenant_id=_TENANT, task_id=task.task_id, goal=goal)
    record_goal_progress(
        store, tenant_id=_TENANT, task_id=task.task_id, goal_ref=goal.revision_ref, results=(_result(_A),)
    )

    revised = revise_checkpointed_goal(store, tenant_id=_TENANT, task_id=task.task_id, change=_change(goal))

    with pytest.raises(StaleGoalRevisionError):
        revise_checkpointed_goal(store, tenant_id=_TENANT, task_id=task.task_id, change=_change(goal))
    checkpoint = _latest(store, task)
    resumed = resume_goal_from_checkpoint(
        checkpoint, tenant_id=_TENANT, task_id=task.task_id, expected_ref=revised.revision_ref
    )
    assert resumed is not None
    assert resumed.verified == ()
    assert resumed.pending_criterion_ids == (_A, _B)
    with pytest.raises(GoalCheckpointRefusedError) as stale:
        resume_goal_from_checkpoint(checkpoint, tenant_id=_TENANT, task_id=task.task_id, expected_ref=goal.revision_ref)
    assert stale.value.reason is GoalCheckpointRefusal.STALE_REVISION

    source = CheckpointAcceptedGoalSource(store=store, tenant_id=_TENANT, task_id=task.task_id)
    assert source.load_current_accepted_goal(tenant_id=_TENANT, goal_id=goal.goal_id) == revised
    assert source.load_current_accepted_goal(tenant_id="tenant-b", goal_id=goal.goal_id) is None
    assert source.load_current_accepted_goal(tenant_id=_TENANT, goal_id=mint_accepted_goal_id()) is None


@pytest.mark.unit
def test_resume_refuses_foreign_missing_and_altered_goal(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.db")
    goal = _goal()
    task = _task(goal)
    unrecorded = _paused(store, task)
    assert _materialize(unrecorded) is CheckpointResumeEligibility.REJECT_GOAL
    recorded = record_accepted_goal(store, tenant_id=_TENANT, task_id=task.task_id, goal=goal)
    assert recorded.runtime is not None
    assert recorded.runtime.goal_state is not None

    def _reason(checkpoint: TaskCheckpoint, *, tenant_id: str = _TENANT, ref=goal.revision_ref):
        with pytest.raises(GoalCheckpointRefusedError) as refused:
            resume_goal_from_checkpoint(checkpoint, tenant_id=tenant_id, task_id=task.task_id, expected_ref=ref)
        return refused.value.reason

    assert _reason(recorded, tenant_id="tenant-b") is GoalCheckpointRefusal.FOREIGN_TENANT
    assert _reason(recorded, ref=None) is GoalCheckpointRefusal.MISSING_GOAL
    assert _reason(recorded, ref=replace(goal.revision_ref, goal_id=mint_accepted_goal_id())) is (
        GoalCheckpointRefusal.FOREIGN_GOAL
    )
    tampered = {**recorded.runtime.goal_state, "goal": {**goal.to_wire(), "objective": "something else"}}
    altered = recorded.model_copy(update={"runtime": recorded.runtime.model_copy(update={"goal_state": tampered})})
    assert _reason(altered) is GoalCheckpointRefusal.ALTERED
    assert _materialize(altered) is CheckpointResumeEligibility.REJECT_GOAL


@pytest.mark.unit
def test_checkpoint_without_goal_reads_as_no_goal(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.db")
    task = _task(None)
    checkpoint = _paused(store, task)
    assert checkpoint.runtime is not None
    old_payload = checkpoint.runtime.model_dump(mode="json")
    del old_payload["goal_state"]
    old = checkpoint.model_copy(update={"runtime": type(checkpoint.runtime).model_validate(old_payload)})

    assert read_goal_checkpoint(old, tenant_id=_TENANT, task_id=task.task_id) is None
    assert resume_goal_from_checkpoint(old, tenant_id=_TENANT, task_id=task.task_id, expected_ref=None) is None
    assert _materialize(old) is CheckpointResumeEligibility.ALLOW_RESUME


@pytest.mark.unit
def test_later_checkpoint_from_a_fresh_runtime_keeps_the_record(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.db")
    goal = _goal()
    task = _task(goal)
    first = _paused(store, task)
    recorded = record_accepted_goal(store, tenant_id=_TENANT, task_id=task.task_id, goal=goal)
    assert first.runtime is not None
    task.runtime.orchestration.runtime_checkpoint = first.runtime
    task.runtime.orchestration.checkpoint_revision = recorded.revision

    saved = LongRunningCoordinator.persist_checkpoint(
        task, store, run_id=first.runtime.run_id, attempt_id=first.runtime.attempt_id
    )

    assert saved.runtime is not None
    assert recorded.runtime is not None
    assert saved.runtime.goal_state == recorded.runtime.goal_state


@pytest.mark.unit
def test_envelope_round_trip_keeps_the_goal_reference() -> None:
    goal = _goal()
    restored = Task.from_envelope(_task(goal).to_envelope())
    assert restored.accepted_goal_ref == goal.revision_ref
    assert "accepted_goal_ref.v1" not in restored.metadata
    assert Task.from_envelope(_task(None).to_envelope()).accepted_goal_ref is None


class _RevisedGraph(ExecutionGraph):
    """Graph shape of the plan-revision writer; the base graph has no revision fields."""

    plan_revision: int = 0
    superseded_results: list[dict[str, object]] = []


def _run_node(recorder: ExecutionTreeRecorder, node_id: str, summary: str) -> None:
    execution_id = mint_execution_id()
    recorder.record_child_started(
        execution_id=execution_id,
        parent_execution_id=next(
            entry.execution_id for entry in recorder.snapshot.entries if entry.parent_execution_id is None
        ),
        graph_node_id=node_id,
    )
    recorder.record_completed(
        execution_id,
        prior_output=ExecutionPriorOutput(
            agent_id="agent-1", summary=summary, status="completed", graph_node_id=node_id
        ),
    )


@pytest.mark.unit
def test_node_invalidated_by_a_plan_revision_is_not_restored_as_completed() -> None:
    task = _task(None)
    run_id, attempt_id = mint_run_id(), mint_attempt_id()
    recorder = ExecutionTreeRecorder.start_root(
        task_id=task.task_id, run_id=run_id, attempt_id=attempt_id, root_execution_id=mint_execution_id()
    )
    _run_node(recorder, "kept", "kept output")
    _run_node(recorder, "redo", "old output")
    revised = _RevisedGraph(
        graph_id="plan-1",
        task_id=task.task_id,
        nodes=[ExecutionNode(node_id="kept", status=ExecutionNodeStatus.COMPLETED), ExecutionNode(node_id="redo")],
        plan_revision=1,
        superseded_results=[{"node_id": "redo", "plan_revision": 0}],
    )
    runtime = build_runtime_checkpoint(
        task, run_id=run_id, attempt_id=attempt_id, graph=revised, execution_tree=recorder.snapshot
    )

    def restore(saved: RuntimeCheckpoint) -> tuple[ExecutionGraph, dict[str, AgentExecutionResult]]:
        graph = ExecutionGraph(
            graph_id="plan-1",
            task_id=task.task_id,
            nodes=[ExecutionNode(node_id="kept"), ExecutionNode(node_id="redo")],
        )
        outputs: dict[str, AgentExecutionResult] = {}
        apply_runtime_checkpoint_to_graph(graph, saved, outputs, run_id=run_id)
        return graph, outputs

    assert runtime.plan_revision == 1
    restarted, outputs = restore(RuntimeCheckpoint.model_validate(runtime.model_dump(mode="json")))
    assert restarted.node_by_id("kept").status is ExecutionNodeStatus.COMPLETED
    assert restarted.node_by_id("redo").status is ExecutionNodeStatus.PENDING
    assert set(outputs) == {"kept"}

    # A graph rebuilt without revision fields must not forget the invalidation.
    apply_runtime_checkpoint_to_task(task, runtime)
    again = build_runtime_checkpoint(task, run_id=run_id, attempt_id=attempt_id, graph=restarted)
    assert again.plan_revision == 1
    assert set(restore(again)[1]) == {"kept"}

    rerun = ExecutionTreeRecorder.from_snapshot(again.execution_tree)
    _run_node(rerun, "redo", "new output")
    done, outputs = restore(again.model_copy(update={"execution_tree": rerun.snapshot}))
    assert done.node_by_id("redo").status is ExecutionNodeStatus.COMPLETED
    assert outputs["redo"].summary == "new output"


@pytest.mark.unit
def test_restore_returns_the_accepted_plan_context_of_the_paused_run(tmp_path: Path) -> None:
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "checkpoints.db")
    task = _task(None)
    task.options.long_running.enabled = True
    task.metadata["plan_revision_context"] = {"plan": {"revision": 2}}
    saved = _paused(store, task)
    resumed = task.model_copy(deep=True)
    resumed.metadata["plan_revision_context"] = {"plan": {"revision": 0}}
    resumed.options.long_running.resume_token = saved.resume_token

    assert LongRunningCoordinator.restore_if_resuming(resumed, store) is not None
    assert resumed.metadata["plan_revision_context"] == {"plan": {"revision": 2}}
