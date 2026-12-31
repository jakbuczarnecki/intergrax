# © Artur Czarnecki. All rights reserved.

"""IIS-W5-04 — scoped goal and task context per agent, typed refusals and manifest."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import pytest
from intergrax.context.contracts import ContextFragment, ContextFragmentSource, replace_context_fragment
from intergrax.contracts.accepted_goal import (
    AcceptedGoal,
    AcceptedGoalId,
    GoalCriterionId,
    GoalSuccessCriterion,
    mint_accepted_goal_id,
)
from intergrax.contracts.actor_identity import ActorKind
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.decision_verification import VerificationStageKind
from intergrax.runtime.nexus.context.context_budget import ContextBudgetPolicy
from intergrax.runtime.nexus.context.context_distribution import (
    CONTEXT_MANIFEST_METADATA_KEY,
    ContextDistributionRefusal,
    ContextDistributionRefused,
)
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.context.shared_context_bridge import hydrate_shared_context_memory
from intergrax.runtime.nexus.context.shared_task_context import (
    SharedArtifactEntry,
    SharedTaskContext,
    load_shared_task_context,
    save_shared_task_context,
)
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.nexus.planning.task_planner import PlanStep
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task_memory.stores.memory_task_memory_store import InMemoryTaskMemoryStore

pytestmark = pytest.mark.unit

_GOAL_ID: AcceptedGoalId = mint_accepted_goal_id()


def _goal(*, tenant_id: str = "t1", revision: int = 1) -> AcceptedGoal:
    criteria = tuple(
        GoalSuccessCriterion(
            criterion_id=GoalCriterionId(criterion_id),
            statement=statement,
            mandatory=True,
            verification_stage_kind=VerificationStageKind("deterministic.domain_oracle"),
            verification_ref="oracle:invoices@1",
            evidence_expectation="artifact digest",
        )
        for criterion_id, statement in (("c-own", "List open invoices"), ("c-other", "Write the summary"))
    )
    return AcceptedGoal(
        goal_id=_GOAL_ID,
        tenant_id=tenant_id,
        revision=revision,
        parent=None,
        objective="Whole goal objective text",
        success_criteria=criteria,
        constraints=("No external writes",),
        scope_refs=("scope:ledger",),
        input_refs=("input:export-1",),
        budget_ref="budget:grant-1",
        policy_refs=("policy:autonomy-1",),
        accepted_by_kind=ActorKind.USER,
        accepted_by_actor_id="user-1",
        accepted_at=datetime(2026, 12, 26, tzinfo=UTC),
    )


def _task(goal: AcceptedGoal | None = None) -> Task:
    task = Task(tenant_id="t1", user_id="u1", message="whole task message", context=TaskContext())
    return task if goal is None else task.model_copy(update={"accepted_goal_ref": goal.revision_ref})


def _node(node_id: str = "n2", depends_on: list[str] | None = None) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="reader", depends_on=depends_on or [])


def _step() -> PlanStep:
    return PlanStep(step_id="n2", description="list invoices", covers_criteria=["c-own"], expected_evidence=["csv"])


def _result(summary: str) -> AgentExecutionResult:
    return AgentExecutionResult(agent_id="writer", run_id="r", status=AgentExecutionStatus.COMPLETED, summary=summary)


def _manifest(bundle: Any) -> dict[tuple[str, str], dict[str, Any]]:
    entries = bundle.metadata[CONTEXT_MANIFEST_METADATA_KEY]
    return {(item["source_type"], item["source_id"]): item for item in entries}


def test_agent_receives_its_part_and_not_the_whole_goal() -> None:
    goal = _goal()
    manager = ContextManager()
    task = _task(goal)
    manager.record_node_output(task, _node("n1"), _result("dependency result"))
    manager.record_node_output(task, _node("n9"), _result("unrelated result"))

    bundle = manager.build_agent_context(
        task, _node(depends_on=["n1"]), {"n1": _result("dependency result")}, plan_step=_step(), accepted_goal=goal
    )

    assert "List open invoices" in bundle.message
    assert "No external writes" in bundle.message
    assert "Write the summary" not in bundle.message
    assert "whole task message" not in bundle.message
    assert "Whole goal objective text" not in bundle.message
    assert set(bundle.prior_outputs) == {"n1"}
    assert _manifest(bundle)["structured_output", "n9"]["reason"] == "not_a_dependency"
    assert "unrelated result" not in str(bundle.metadata[CONTEXT_MANIFEST_METADATA_KEY])


@pytest.mark.parametrize(
    ("tenant_id", "task_revision", "reason"),
    [
        ("t2", 1, ContextDistributionRefusal.FOREIGN_TENANT),
        ("t1", 2, ContextDistributionRefusal.STALE_GOAL),
    ],
)
def test_foreign_or_stale_goal_is_refused(
    tenant_id: str, task_revision: int, reason: ContextDistributionRefusal
) -> None:
    goal = _goal(tenant_id=tenant_id)
    task = _task().model_copy(update={"accepted_goal_ref": replace(goal.revision_ref, revision=task_revision)})

    with pytest.raises(ContextDistributionRefused) as refused:
        ContextManager().build_agent_context(task, _node(), {}, plan_step=_step(), accepted_goal=goal)

    assert refused.value.reason is reason


def test_mandatory_part_is_refused_rather_than_cut() -> None:
    goal = _goal()
    manager = ContextManager(budget_policy=ContextBudgetPolicy(max_chars=80, max_tokens_estimate=20))

    with pytest.raises(ContextDistributionRefused) as refused:
        manager.build_agent_context(_task(goal), _node(), {}, plan_step=_step(), accepted_goal=goal)

    assert refused.value.reason is ContextDistributionRefusal.MANDATORY_OVER_BUDGET


def test_foreign_artifact_is_left_out_with_its_reason() -> None:
    task = _task()
    save_shared_task_context(
        task,
        SharedTaskContext(
            task_id=task.task_id,
            artifacts={
                "foreign": SharedArtifactEntry(artifact_id="a", kind="text", tenant_id="t2", task_id=task.task_id)
            },
        ),
    )

    bundle = ContextManager().build_agent_context(task, _node(), {})

    assert bundle.shared_context is not None
    assert "foreign" not in bundle.shared_context.artifacts
    entry = _manifest(bundle)["artifact", "foreign"]
    assert (entry["disposition"], entry["reason"], entry["freshness"]) == ("denied", "foreign_tenant", "unknown")


def test_withdrawn_output_is_not_distributed_and_stays_in_history() -> None:
    manager = ContextManager()
    task = _task()
    manager.record_node_output(task, _node("n1"), _result("old result"))
    stale_view = load_shared_task_context(task)
    assert stale_view is not None
    stale_view = stale_view.model_copy(update={"withdrawn_outputs": []})

    manager.withdraw_node_outputs(task, node_ids=["n1"], reason="plan_revision")
    # A writer rebuilt from an older view must not restore the entry.
    save_shared_task_context(task, stale_view)
    bundle = manager.build_agent_context(task, _node(depends_on=["n1"]), {"n1": _result("old result")})

    assert "old result" not in bundle.message
    assert "n1" not in bundle.prior_outputs
    assert _manifest(bundle)["dependency_output", "n1"]["reason"] == "superseded"
    assert "old result" not in str(manager.apply_to_task(task, bundle).metadata)
    shared = load_shared_task_context(task)
    assert shared is not None
    assert shared.withdrawn_outputs[0]["superseded"] is True
    assert shared.withdrawn_outputs[0]["entry"]["summary"] == "old result"


def test_recording_again_makes_the_new_output_current() -> None:
    manager = ContextManager()
    task = _task()
    manager.record_node_output(task, _node("n1"), _result("old result"))
    manager.withdraw_node_outputs(task, node_ids=["n1"], reason="plan_revision")

    shared = manager.record_node_output(task, _node("n1"), _result("new result"))

    assert shared.withdrawn_node_ids() == frozenset()
    assert shared.structured_outputs["n1"]["summary"] == "new result"
    assert shared.withdrawn_outputs[0]["entry"]["summary"] == "old result"


def test_hydration_deletes_a_withdrawn_entry_from_task_memory() -> None:
    manager = ContextManager()
    task = _task()
    store = InMemoryTaskMemoryStore()
    shared = manager.record_node_output(task, _node("n1"), _result("old result"))
    hydrate_shared_context_memory(store, tenant_id="t1", task_id=task.task_id, shared=shared)

    shared = manager.withdraw_node_outputs(task, node_ids=["n1"], reason="plan_revision")
    hydrate_shared_context_memory(store, tenant_id="t1", task_id=task.task_id, shared=shared)

    assert store.get(tenant_id="t1", task_id=task.task_id, namespace=shared.memory_namespace, key="n1") is None


def test_criterion_refs_are_optional_and_survive_replacement() -> None:
    plain = ContextFragment(
        fragment_id="f",
        source=ContextFragmentSource.TASK_MESSAGE,
        source_id="s",
        content="x",
        token_estimate=1,
        relevance_score=1.0,
        freshness_score=1.0,
        confidence_score=1.0,
        mandatory=False,
    )
    tagged = replace_context_fragment(plain, criterion_refs=("c-own",))

    assert plain.criterion_refs == ()
    assert replace_context_fragment(tagged, content="y").criterion_refs == ("c-own",)
