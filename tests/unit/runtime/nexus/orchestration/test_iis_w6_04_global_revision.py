# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS-W6-04: a disproved design assumption revises the accepted plan and invalidates what rested on it."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.execution_identity import (
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    validate_task_id,
)
from intergrax.contracts.idempotency_store import InvocationUncertaintyError
from intergrax.runtime.long_running.checkpoint_builder import apply_runtime_checkpoint_to_graph
from intergrax.runtime.long_running.execution_tree_checkpoint import (
    ExecutionPriorOutput,
    ExecutionTreeRecorder,
)
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.nexus.agent_router import AgentRoutingError
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNodeStatus, SupersededNodeResult
from intergrax.runtime.nexus.execution.graph_builder import plan_to_execution_graph
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration import planning_runner as runner_module
from intergrax.runtime.nexus.orchestration.planning_runner import NexusPlanningRunner, _PlanAdmission
from intergrax.runtime.nexus.planning.plan_revision import (
    ASSUMPTION_REVISION_METADATA_KEY,
    DESIGN_ASSUMPTIONS_PLAN_METADATA_KEY,
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    REFUSAL_EQUIVALENT_STRATEGY,
    REFUSAL_STALE_REVISION,
    REFUSAL_UNPROVEN_ASSUMPTION,
    REFUSAL_UNSETTLED_EFFECT,
    PlanRevisionContext,
    _Refusal,
    _require_settled,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit

_DECLARED = json.dumps(
    {"api-is-paged": {"statement": "the source API is paged", "step_ids": ["b"], "check_step_id": "c"}}
)


def _step(step_id: str, description: str = "work", depends_on: tuple[str, ...] = ()) -> PlanStep:
    return PlanStep(
        step_id=step_id,
        agent_id="echo",
        capability="echo.basic",
        description=description,
        depends_on=list(depends_on),
    )


def _plan(task_id: str, check: str = "probe one page", *, plan_id: str = "p1") -> NexusPlan:
    return NexusPlan(
        plan_id=plan_id,
        task_id=task_id,
        classification="",
        steps=[_step("a"), _step("b"), _step("c", check), _step("d", depends_on=("b",))],
        plan_metadata={DESIGN_ASSUMPTIONS_PLAN_METADATA_KEY: _DECLARED} if plan_id == "p1" else {},
    )


class _Planner:
    def __init__(self, check: str) -> None:
        self.check = check

    def plan(self, task, registry):
        return _plan(task.task_id, self.check, plan_id="p-new")


def _runner(check: str) -> NexusPlanningRunner:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return NexusPlanningRunner(
        classifier=MagicMock(),
        planner=_Planner(check),
        registry=registry,
        hitl=MagicMock(),
        publish=AsyncMock(),
        finish_task=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
    )


def _paused_task(*, check_used_tools: bool = False) -> tuple[Task, str]:
    """``a`` and ``b`` completed, the check step ``c`` failed, ``d`` not started."""
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    plan = _plan(task.task_id)
    run_id, attempt_id, root = mint_run_id(), mint_attempt_id(), mint_execution_id()
    recorder = ExecutionTreeRecorder.start_root(
        task_id=validate_task_id(task.task_id),
        run_id=run_id,
        attempt_id=attempt_id,
        root_execution_id=root,
    )
    graph = plan_to_execution_graph(plan)
    failed_execution = ""
    for node_id in ("a", "b", "c"):
        failed = node_id == "c"
        execution_id = mint_execution_id()
        recorder.record_child_started(execution_id=execution_id, parent_execution_id=root, graph_node_id=node_id)
        output = ExecutionPriorOutput(agent_id="echo", summary=node_id, status="failed" if failed else "completed")
        if failed:
            recorder.record_failed(execution_id, prior_output=output)
            failed_execution = str(execution_id)
        else:
            recorder.record_completed(execution_id, prior_output=output)
        node = graph.node_by_id(node_id)
        node.status = ExecutionNodeStatus.FAILED if failed else ExecutionNodeStatus.COMPLETED
        node.execution_result = AgentExecutionResult(
            agent_id="echo",
            run_id=run_id,
            status=AgentExecutionStatus.FAILED if failed else AgentExecutionStatus.COMPLETED,
            summary=node_id,
            used_tools=["probe"] if failed and check_used_tools else [],
        )
    task.metadata["replan_policy.v1"] = {}
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()
    task.runtime.orchestration.checkpoint_id = "ckpt-1"
    task.runtime.orchestration.runtime_checkpoint = RuntimeCheckpoint(
        run_id=run_id,
        attempt_id=attempt_id,
        execution_tree=recorder.snapshot,
        graph_snapshot=graph.model_dump(mode="json"),
        node_states={node.node_id: node.status.value for node in graph.nodes},
    )
    return task, failed_execution


def _claim(execution_id: str, **changes: object) -> dict[str, object]:
    return {
        "assumption_id": "api-is-paged",
        "parent_plan_id": "p1",
        "parent_revision": 0,
        "evidence_execution_id": execution_id,
        **changes,
    }


def _revise(runner: NexusPlanningRunner, task: Task, claim: object):
    admission = _PlanAdmission(plan=_plan(task.task_id), errors=[], proposed_step_count=4)
    return runner._revise_for_failed_assumption(task, None, admission, claim)


def _record(task: Task) -> dict[str, object]:
    return json.loads(task.metadata[ASSUMPTION_REVISION_METADATA_KEY])


@pytest.fixture(autouse=True)
def _replan_budget(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    charge = MagicMock()
    monkeypatch.setattr(runner_module, "consume_replan", charge)
    return charge


def test_proven_failure_revises_the_plan_and_reruns_only_what_rested_on_it(_replan_budget: MagicMock) -> None:
    task, failed_execution = _paused_task()

    admission, revised = _revise(_runner("read the cursor contract"), task, _claim(failed_execution))

    assert revised and not admission.errors
    assert (admission.plan.plan_id, admission.plan.revision) == ("p1", 1)
    assert json.loads(admission.plan.plan_metadata[DESIGN_ASSUMPTIONS_PLAN_METADATA_KEY]) == {}
    record = json.loads(admission.plan.plan_metadata[ASSUMPTION_REVISION_METADATA_KEY])
    assert record["failed_assumption"]["statement"] == "the source API is paged"
    assert record["failed_assumption"]["evidence_execution_id"] == failed_execution
    assert record["parent_revision"] == 0 and record["revision"] == 1
    assert record["invalidated"] == ["b", "c"]
    assert record["preserved"] == ["a"]
    _replan_budget.assert_called_once()

    checkpoint = task.runtime.orchestration.runtime_checkpoint
    restored = plan_to_execution_graph(admission.plan)
    apply_runtime_checkpoint_to_graph(restored, checkpoint, {}, run_id=checkpoint.run_id)
    assert restored.node_by_id("a").status is ExecutionNodeStatus.COMPLETED
    for node_id in ("b", "c", "d"):
        assert restored.node_by_id(node_id).status is ExecutionNodeStatus.PENDING
        assert restored.node_by_id(node_id).execution_result is None


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"evidence_execution_id": "the model says the API is not paged"}, REFUSAL_UNPROVEN_ASSUMPTION),
        ({"assumption_id": "invented"}, REFUSAL_UNPROVEN_ASSUMPTION),
        ({"objective": "solve something else"}, REFUSAL_UNPROVEN_ASSUMPTION),
        ({"parent_revision": 3}, REFUSAL_STALE_REVISION),
    ],
)
def test_unproven_or_stale_claim_changes_nothing(changes: dict[str, object], refusal: str) -> None:
    task, failed_execution = _paused_task()
    checkpoint = task.runtime.orchestration.runtime_checkpoint

    admission, revised = _revise(_runner("other"), task, _claim(failed_execution, **changes))

    assert not revised and not admission.errors
    assert admission.plan.revision == 0
    assert _record(task)["refusals"] == [refusal]
    assert task.runtime.orchestration.runtime_checkpoint == checkpoint


@pytest.mark.parametrize(
    ("check", "used_tools", "refusal"),
    [
        ("probe one page", False, REFUSAL_EQUIVALENT_STRATEGY),
        ("read the cursor contract", True, REFUSAL_UNSETTLED_EFFECT),
    ],
)
def test_refused_revision_stops_and_keeps_the_accepted_revision(check: str, used_tools: bool, refusal: str) -> None:
    task, failed_execution = _paused_task(check_used_tools=used_tools)
    checkpoint = task.runtime.orchestration.runtime_checkpoint
    accepted = task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY]

    admission, revised = _revise(_runner(check), task, _claim(failed_execution))

    assert not revised
    assert admission.errors == [f"failed_assumption_not_revised:{refusal}"]
    assert task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] == accepted
    assert task.runtime.orchestration.runtime_checkpoint == checkpoint


@pytest.mark.parametrize("snapshot_revision", [0, 1])
def test_every_checkpoint_restore_keeps_the_superseded_history(snapshot_revision: int) -> None:
    """The rebuilt graph is at revision 1: a snapshot of the same or of an earlier revision."""
    task, _ = _paused_task()
    checkpoint = task.runtime.orchestration.runtime_checkpoint
    stored = plan_to_execution_graph(_plan(task.task_id))
    stored.plan_revision = snapshot_revision
    stored.superseded_results.append(
        SupersededNodeResult(
            node_id="b",
            plan_revision=0,
            execution_result=AgentExecutionResult(
                agent_id="echo", run_id=checkpoint.run_id, status=AgentExecutionStatus.COMPLETED, summary="b"
            ),
        )
    )
    graph = plan_to_execution_graph(_plan(task.task_id))
    graph.plan_revision = 1

    refused = GraphExecutor._restore_checkpoint_topology(
        MagicMock(),
        graph,
        task,
        checkpoint.model_copy(update={"graph_snapshot": stored.model_dump(mode="json"), "plan_revision": None}),
    )

    assert refused is None
    assert graph.superseded_results == stored.superseded_results


@pytest.mark.parametrize(
    ("error", "settled"),
    [
        (InvocationUncertaintyError("no outcome"), False),
        (TimeoutError(), False),
        (AgentRoutingError("none", reason_code="no_agent"), True),
    ],
)
def test_node_set_aside_by_an_error_is_not_rerun_over_an_open_effect(error: Exception, settled: bool) -> None:
    graph = plan_to_execution_graph(_plan("task-set-aside"))
    node = graph.nodes[0]
    executor = MagicMock()
    executor._require_run_id.return_value = mint_run_id()

    GraphExecutor._set_aside(executor, node, error, [], None)

    assert node.status is ExecutionNodeStatus.FAILED
    if settled:
        _require_settled(graph, {node.node_id})
    else:
        with pytest.raises(_Refusal):
            _require_settled(graph, {node.node_id})


def test_recorded_failure_of_a_declared_test_is_claimed_by_the_runtime() -> None:
    task, failed_execution = _paused_task()
    context = PlanRevisionContext.from_metadata(task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY])

    claim = runner_module._refuted_assumption(context, task.runtime.orchestration.runtime_checkpoint)

    assert claim is not None
    assert (claim["assumption_id"], claim["evidence_execution_id"]) == ("api-is-paged", failed_execution)
    admission, revised = _revise(_runner("read the cursor contract"), task, claim)
    assert revised and not admission.errors


def test_no_claim_without_a_recorded_failure() -> None:
    task, _ = _paused_task()
    context = PlanRevisionContext(plan=_plan(task.task_id, plan_id="p1"))

    assert runner_module._refuted_assumption(context, None) is None


def test_replan_feedback_of_pending_nodes_reaches_the_repair_request_bounded() -> None:
    task, _ = _paused_task()
    snapshot = task.runtime.orchestration.runtime_checkpoint.graph_snapshot
    snapshot["nodes"][-1]["metadata"]["replan_feedback"] = ["x" * 1000, 7]

    feedback = runner_module._replan_feedback(task.runtime.orchestration.runtime_checkpoint)

    assert feedback == ["x" * 300]
