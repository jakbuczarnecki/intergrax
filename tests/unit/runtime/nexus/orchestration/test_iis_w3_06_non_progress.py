# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""IIS-W3-06: stagnation is detected from recorded facts, productive work continues."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.progress_verdict import (
    NonProgressKind,
    ProgressAction,
    ProgressObservation,
    ToolAttemptFact,
)
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.orchestration import planning_runner as runner_module
from intergrax.runtime.nexus.orchestration.non_progress import (
    assess_progress,
    history_from_plan,
    observe_graph_progress,
    plan_signature,
    record_alternative,
    with_history,
)
from intergrax.runtime.nexus.orchestration.planning_runner import NexusPlanningRunner, _PlanAdmission
from intergrax.runtime.nexus.planning.plan_loop_models import PlanLoopPolicy
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit

_POLICY = PlanLoopPolicy()


def _plan(description: str = "work", *, plan_id: str = "p1", revision: int = 0, task_id: str = "t1") -> NexusPlan:
    return NexusPlan(
        plan_id=plan_id,
        task_id=task_id,
        classification="",
        revision=revision,
        steps=[PlanStep(step_id="s1", agent_id="a", description=description)],
    )


def _obs(
    revision: int = 0,
    signature: str = "sig",
    *,
    plan_id: str = "p1",
    admitted: bool = True,
    evidence: tuple[str, ...] = (),
    satisfied: tuple[str, ...] | None = None,
    attempts: tuple[ToolAttemptFact, ...] = (),
    running: tuple[str, ...] = (),
    alternative_for: str | None = None,
) -> ProgressObservation:
    return ProgressObservation(
        plan_id=plan_id,
        plan_revision=revision,
        plan_signature=signature,
        admitted=admitted,
        evidence=evidence,
        satisfied_criteria=satisfied,
        unmet_criteria=("c1",),
        tool_attempts=attempts,
        running_operations=running,
        alternative_for=alternative_for,
    )


def test_plan_signature_ignores_ids_and_sees_changed_work() -> None:
    assert plan_signature(_plan()) == plan_signature(_plan(plan_id="other", revision=3))
    assert plan_signature(_plan()) != plan_signature(_plan("different work"))


def test_repeated_equivalent_plan_is_stagnation() -> None:
    history = (_obs(0), _obs(0, plan_id="p2"), _obs(0, plan_id="p3"))

    verdict = assess_progress(history, _POLICY)

    assert verdict.action is ProgressAction.ALTERNATIVE
    assert verdict.kind is NonProgressKind.REPEATED_PLAN
    assert verdict.unmet_criteria == ("c1",)


def test_revisions_without_criterion_progress_are_stagnation() -> None:
    history = (_obs(0, "a"), _obs(1, "b"), _obs(2, "c"))

    verdict = assess_progress(history, _POLICY)

    assert verdict.kind is NonProgressKind.REVISIONS_WITHOUT_PROGRESS


@pytest.mark.parametrize(
    "latest",
    [
        _obs(2, "c", evidence=("new",)),
        _obs(2, "c", satisfied=("c1",)),
        _obs(2, "c", running=("op-1",)),
    ],
)
def test_slow_productive_work_continues(latest: ProgressObservation) -> None:
    history = (_obs(0, "a"), _obs(1, "b"), latest)

    assert assess_progress(history, _POLICY).action is ProgressAction.CONTINUE


def test_identical_tool_retries_without_new_evidence() -> None:
    call = ToolAttemptFact(operation="search", arguments_digest="d1")
    history = tuple(_obs(admitted=False, attempts=(call,)) for _ in range(3))

    verdict = assess_progress(history, _POLICY)

    assert verdict.kind is NonProgressKind.IDENTICAL_TOOL_RETRY
    assert verdict.repeated_element == "tool:search:d1"


def test_same_call_returning_new_results_continues() -> None:
    history = tuple(
        _obs(admitted=False, attempts=(ToolAttemptFact("poll", "d1", evidence_digest=f"r{index}"),))
        for index in range(4)
    )

    assert assess_progress(history, _POLICY).action is ProgressAction.CONTINUE


def test_alternative_gets_its_own_chance_then_budget_is_exhausted() -> None:
    stagnant = (_obs(0, "a"), _obs(1, "b"), _obs(2, "c"))
    element = assess_progress(stagnant, _POLICY).repeated_element
    after = (*stagnant, _obs(3, "d", alternative_for=element))

    assert assess_progress(after, _POLICY).action is ProgressAction.CONTINUE
    exhausted = (*after, _obs(4, "e"), _obs(5, "f"))
    assert assess_progress(exhausted, _POLICY).action is ProgressAction.STOP


def test_graph_entry_point_keeps_history_with_the_plan() -> None:
    metadata: dict[str, object] = {PLAN_REVISION_CONTEXT_METADATA_KEY: PlanRevisionContext(plan=_plan()).to_metadata()}
    graph = ExecutionGraph(
        graph_id="p1",
        task_id="t1",
        nodes=[
            ExecutionNode(
                node_id="s1",
                agent_id="a",
                status=ExecutionNodeStatus.COMPLETED,
                execution_result=AgentExecutionResult(
                    agent_id="a",
                    run_id="r1",
                    status=AgentExecutionStatus.COMPLETED,
                    evidence=[{"ref": "x"}],
                ),
            )
        ],
    )

    verdict = observe_graph_progress(metadata, graph)
    assert verdict is not None
    record_alternative(metadata, verdict)

    context = PlanRevisionContext.from_metadata(metadata[PLAN_REVISION_CONTEXT_METADATA_KEY])
    assert context is not None
    assert len(history_from_plan(context.plan)) == 1
    assert observe_graph_progress({}, graph) is None


class _Planner:
    def __init__(self, description: str) -> None:
        self.calls = 0
        self._description = description

    def plan(self, task, registry):
        self.calls += 1
        return _plan(self._description, plan_id="p-new", task_id=task.task_id)


def _runner(planner) -> NexusPlanningRunner:
    return NexusPlanningRunner(
        classifier=MagicMock(),
        planner=planner,
        registry=AgentRegistry(),
        hitl=MagicMock(),
        publish=AsyncMock(),
        finish_task=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
    )


def _resumed_task(history: tuple[ProgressObservation, ...]) -> Task:
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    plan = with_history(_plan(task_id=task.task_id), history)
    task.metadata[PLAN_REVISION_CONTEXT_METADATA_KEY] = PlanRevisionContext(plan=plan).to_metadata()
    task.runtime.orchestration.checkpoint_id = "ckpt-1"
    return task


def test_restart_reads_the_stored_plan_and_history() -> None:
    task = _resumed_task((_obs(0, "a"), _obs(1, "b")))

    restored = _runner(_Planner("x"))._restored_context(task)

    assert restored is not None
    assert len(history_from_plan(restored.plan)) == 2


def test_context_without_a_checkpoint_is_not_trusted() -> None:
    task = _resumed_task(())
    task.runtime.orchestration.checkpoint_id = None

    assert _runner(_Planner("x"))._restored_context(task) is None


@pytest.mark.parametrize(
    ("description", "errors", "expected"),
    [
        ("work", [], "planner_returned_equivalent_plan"),
        ("new approach", ["invalid"], "alternative_invalid"),
    ],
)
def test_restart_mid_stagnation_stops_when_no_alternative_exists(
    monkeypatch: pytest.MonkeyPatch,
    description: str,
    errors: list[str],
    expected: str,
) -> None:
    signature = plan_signature(_plan())
    history = (_obs(0, signature), _obs(1, signature, plan_id="p2"), _obs(2, signature, plan_id="p3"))
    task = _resumed_task(history)
    runner = _runner(_Planner(description))
    monkeypatch.setattr(runner_module, "consume_replan", lambda: None)
    monkeypatch.setattr(runner, "_validate", lambda *args: errors)
    admission = _PlanAdmission(plan=_plan(task_id=task.task_id), errors=[], proposed_step_count=1)

    result, _ = runner._react_to_non_progress(task, None, admission, history, goal=None, restored=True)

    assert result.errors and expected in result.errors[0]
    assert result.stop_kind is None
    assert task.metadata["progress_verdict.v1"]["action"] == "stop"


def test_exhausted_replan_budget_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    history = (_obs(0, "a"), _obs(1, "b"), _obs(2, "c"))
    task = _resumed_task(history)
    planner = _Planner("new approach")
    runner = _runner(planner)

    def _refuse() -> None:
        raise runner_module.ExecutionBudgetError("replans exhausted")

    monkeypatch.setattr(runner_module, "consume_replan", _refuse)
    admission = _PlanAdmission(plan=_plan(task_id=task.task_id), errors=[], proposed_step_count=1)

    result, _ = runner._react_to_non_progress(task, None, admission, history, goal=None, restored=False)

    assert planner.calls == 0
    assert "replan_budget_exhausted" in result.errors[0]
