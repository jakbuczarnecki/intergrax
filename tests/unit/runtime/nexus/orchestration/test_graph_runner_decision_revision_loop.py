# © Artur Czarnecki. All rights reserved.

"""Graph-final Decision revision loop on the real GraphExecutor and the real Decision gate."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult
from intergrax.contracts.decision_flow_gate import DecisionFlowHostAction
from intergrax.contracts.decision_identity import next_decision_version
from intergrax.contracts.decision_resolution import DecisionResolution
from intergrax.contracts.decision_revision import (
    DecisionRevisionDisposition,
    decision_revision_policy,
)
from intergrax.contracts.decision_verification import validate_verification_stage_kind
from intergrax.contracts.decision_verification_stage import (
    VerificationStageRegistration,
    verification_stage_registry,
)
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.decision_flow import (
    CanonicalDecisionFlowGate,
    DecisionFlowGateCapabilities,
    DecisionFlowScope,
)
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.execution.active_decision_lifecycle_host import (
    bind_active_decision_lifecycle_host,
    reset_active_decision_lifecycle_host,
)
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.decision_exposure_collector import (
    DecisionExposureCandidateCollector,
)
from intergrax.runtime.execution.decision_exposure_selection_composition import (
    compose_decision_exposure_selection,
)
from intergrax.runtime.execution.decision_lifecycle_host import CanonicalDecisionLifecycleHost
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    InMemoryExecutionTerminalStore,
)
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration.graph_runner import NexusGraphRunner
from intergrax.runtime.nexus.orchestration.nexus_decision_exposure import (
    NexusDecisionExposureRunSession,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_trace import TaskTraceEmitter
from testing_support.builder import build_task_for_tests
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.runtime_event_metric_scope_for_tests import (
    open_runtime_event_metric_scope_for_tests,
)
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent
from tests.unit.runtime.nexus.orchestration._decision_revision_stages import (
    ChallengedStage,
    PassedStage,
    RecordingHumanReviewPort,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _CountingAgent(UaepPipelineStubAgent):
    """Counts runs; a run carrying critic_feedback yields the revised answer."""

    def __init__(self, *, agent_id: str, capability: str) -> None:
        super().__init__(agent_id=agent_id, capability=capability)
        self.calls = 0
        self.feedback_seen: list[object] = []
        self.on_call = None

    async def run_step(self, step, ctx):  # type: ignore[override]
        self.calls += 1
        metadata = dict(ctx.request.metadata) if ctx.request is not None else {}
        feedback = metadata.get("critic_feedback")
        self.feedback_seen.append(feedback)
        if self.on_call is not None:
            self.on_call(self.calls)
        out = await super().run_step(step, ctx)
        if feedback:
            return out.model_copy(update={"summary": "revised answer", "data": {"answer": "revised answer"}})
        return out


@dataclass(frozen=True, slots=True)
class _ChallengeUntilRevised:
    kind: str = "test.stage"
    execution_class: object = ChallengedStage.__dataclass_fields__["execution_class"].default

    async def verify(self, candidate):
        content: AgentExecutionResult = candidate.artifact.content
        if "revised" in (content.summary or ""):
            return await PassedStage(kind=self.kind).verify(candidate)
        return await ChallengedStage(kind=self.kind).verify(candidate)


@dataclass(frozen=True, slots=True)
class _DetachingStage:
    """Delegates to ``inner`` and detaches the final node's result, so no node matches the judged result."""

    inner: object
    detach: object

    @property
    def kind(self) -> str:
        return self.inner.kind

    @property
    def execution_class(self):
        return self.inner.execution_class

    async def verify(self, candidate):
        self.detach()
        return await self.inner.verify(candidate)


_PAUSE_SENTINEL = object()
_fail_marker = object()


def _cancel_on_second(call: int, task) -> None:
    if call == 2:
        CancellationCoordinator.request(task, reason="stop")


class _RevisionFailingValidation:
    """Marks the revision run of the final agent invalid (the first pass stays valid)."""

    def __init__(self, agent: _CountingAgent, _marker: object) -> None:
        self._agent = agent

    def validate(self, execution, **_kwargs):
        from intergrax.contracts.validation import ValidationResult

        if execution.agent_id == "agent_c" and self._agent.calls >= 2:
            return ValidationResult(valid=False, errors=["revision_failed"])
        return ValidationResult(valid=True)


class _Observer:
    def __init__(self) -> None:
        self.started: list[tuple[str, int]] = []

    def lifecycle_started(self, state) -> None:
        self.started.append((state.identity.decision_id, state.identity.version))

    def lifecycle_transitioned(self, *, previous_state, new_state) -> None:
        return None

    def lifecycle_terminal(self, state) -> None:
        return None


def _gate(stage, *, max_revisions: int, human_port=None) -> CanonicalDecisionFlowGate:
    registry = verification_stage_registry(
        (
            VerificationStageRegistration(
                kind=validate_verification_stage_kind(stage.kind),
                stage=stage,
                required=True,
            ),
        ),
    )
    return CanonicalDecisionFlowGate(
        capabilities=DecisionFlowGateCapabilities(
            verification_pipeline=VerificationPipeline(registry=registry),
            revision_policy=decision_revision_policy(max_revisions=max_revisions),
            scopes=frozenset({DecisionFlowScope.GRAPH_FINAL}),
            request_human_on_revision_exhausted=human_port is not None,
            human_review_port=human_port,
        ),
    )


async def _run(
    *, stage, max_revisions: int, human_port=None, third_on_call=None, detach_final_node: bool = False
) -> SimpleNamespace:
    registry = AgentRegistry()
    agents = {
        "a": _CountingAgent(agent_id="agent_a", capability="cap.a"),
        "b": _CountingAgent(agent_id="agent_b", capability="cap.b"),
        "c": _CountingAgent(agent_id="agent_c", capability="cap.c"),
    }
    for agent in agents.values():
        registry.register(agent)
    task = build_task_for_tests(
        seed="graph-final-revision-real",
        tenant_id="tenant",
        user_id="user",
        message="hello",
    ).model_copy(update={"state": TaskState.RUNNING})
    if third_on_call is not None and third_on_call is _cancel_on_second:
        agents["c"].on_call = lambda n: third_on_call(n, task)
    graph = ExecutionGraph(
        graph_id="graph_rev",
        task_id=task.task_id,
        nodes=[
            ExecutionNode(node_id="n1", agent_id="agent_a", capability="cap.a"),
            ExecutionNode(node_id="n2", agent_id="agent_b", capability="cap.b", depends_on=["n1"]),
            ExecutionNode(node_id="n3", agent_id="agent_c", capability="cap.c", depends_on=["n2"]),
        ],
    )
    executor = GraphExecutor(registry)
    if detach_final_node:

        def _detach_final_result() -> None:
            graph.nodes[2].execution_result = None

        stage = _DetachingStage(stage, _detach_final_result)
    if third_on_call is _fail_marker:
        executor.apply_validation_engine(_RevisionFailingValidation(agents["c"], third_on_call))
        executor.set_retry_policy(RetryPolicy(max_retries=0))
    hitl = MagicMock()
    hitl.run_before_human_pause = AsyncMock(return_value=_PAUSE_SENTINEL)
    observer = _Observer()
    events = MagicMock()
    events.publish = AsyncMock()
    events.publish_from_task_state = AsyncMock()
    runner = NexusGraphRunner(
        registry=registry,
        graph_executor=executor,
        validation_engine=MagicMock(),
        composer=FinalResponseComposer(),
        hitl=hitl,
        events=events,
        finish_task=AsyncMock(),
        finalize_trace=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
        attempt_lifecycle=AttemptLifecycleService(InMemoryAttemptLifecycleStore()),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
        decision_flow_gate=_gate(stage, max_revisions=max_revisions, human_port=human_port),
    )
    session = NexusDecisionExposureRunSession(
        collector=DecisionExposureCandidateCollector(),
        selection=compose_decision_exposure_selection(),
        graph_final_gate_enabled=True,
    )
    runner.decision_exposure_session = session
    token = bind_active_decision_lifecycle_host(CanonicalDecisionLifecycleHost(observer=observer))
    metric_scope = open_runtime_event_metric_scope_for_tests(task_id=task.task_id, run_id="r")
    tree = None
    try:
        with bound_graph_execution_context():
            try:
                outcome = await runner.run(
                    task,
                    plan=NexusPlan(task_id=task.task_id, classification="test"),
                    graph=graph,
                    lifecycle=TaskLifecycle(),
                    trace_emitter=MagicMock(spec=TaskTraceEmitter),
                    runtime_event_metric_scope=metric_scope,
                )
            finally:
                if executor._execution_tree_recorder is not None:  # noqa: SLF001
                    tree = executor._execution_tree_recorder.snapshot  # noqa: SLF001
    finally:
        metric_scope.close()
        reset_active_decision_lifecycle_host(token)
    return SimpleNamespace(
        task=task,
        agents=agents,
        graph=graph,
        outcome=outcome,
        session=session,
        observer=observer,
        tree=tree,
        hitl=hitl,
    )


@pytest.mark.asyncio
async def test_revision_reruns_only_final_node_and_keeps_first_pass_tree() -> None:
    run = await _run(stage=_ChallengeUntilRevised(), max_revisions=1)
    assert run.task.state is TaskState.COMPLETED
    assert run.agents["a"].calls == 1
    assert run.agents["b"].calls == 1
    assert run.agents["c"].calls == 2
    assert run.agents["c"].feedback_seen[0] is None
    assert run.agents["c"].feedback_seen[1]
    assert "critic_feedback" not in run.graph.nodes[2].metadata
    assert "decision_revision_rerun" not in run.graph.nodes[2].metadata
    by_node: dict[str, list] = {}
    for entry in run.tree.entries:
        if entry.graph_node_id is not None:
            by_node.setdefault(entry.graph_node_id, []).append(entry)
    assert [len(by_node[n]) for n in ("n1", "n2", "n3")] == [1, 1, 2]
    first, second = by_node["n3"]
    assert second.resumed_from_execution_id == first.execution_id
    assert run.tree.entry_by_graph_node_id("n3").execution_id == second.execution_id
    assert len(run.session.graph_final_flow_results) == 2


@pytest.mark.asyncio
async def test_exhausted_budget_yields_exhausted_and_rejected_record_with_versioned_candidates() -> None:
    run = await _run(stage=ChallengedStage(kind="test.stage"), max_revisions=1)
    assert run.task.state is TaskState.FAILED
    results = run.session.graph_final_flow_results
    assert len(results) == 2
    assert results[0].revision_decision.disposition is DecisionRevisionDisposition.ALLOWED
    last = results[1]
    assert last.revision_decision.disposition is DecisionRevisionDisposition.EXHAUSTED
    assert last.host_action is DecisionFlowHostAction.BLOCK
    assert last.resolution_record is not None
    assert last.resolution_record.resolution is DecisionResolution.REJECTED
    first_version = results[0].candidate.identity.version
    assert results[1].candidate.identity.version == next_decision_version(first_version)
    assert len({r.candidate.identity.decision_id for r in results}) == 1
    assert results[1].candidate.lineage.parents[0] == results[0].candidate.lineage.current
    assert [v for _id, v in run.observer.started] == [first_version, next_decision_version(first_version)]
    assert run.agents["c"].calls == 2


@pytest.mark.asyncio
async def test_exhaustion_with_human_review_port_ends_pending_human() -> None:
    port = RecordingHumanReviewPort()
    run = await _run(stage=ChallengedStage(kind="test.stage"), max_revisions=1, human_port=port)
    last = run.session.graph_final_flow_results[-1]
    assert last.host_action is DecisionFlowHostAction.PENDING_HUMAN
    assert last.revision_decision.disposition is DecisionRevisionDisposition.EXHAUSTED
    assert port.pending is not None
    assert run.task.state is not TaskState.COMPLETED
    assert run.hitl.run_before_human_pause.await_count == 1
    assert run.outcome.early_result is _PAUSE_SENTINEL


@pytest.mark.asyncio
async def test_zero_budget_never_reruns_and_fails_with_rejected_record() -> None:
    run = await _run(stage=ChallengedStage(kind="test.stage"), max_revisions=0)
    assert run.task.state is TaskState.FAILED
    assert run.agents["c"].calls == 1
    results = run.session.graph_final_flow_results
    assert len(results) == 1
    assert results[0].resolution_record.resolution is DecisionResolution.REJECTED


@pytest.mark.asyncio
async def test_cancellation_during_revision_ends_cancelled() -> None:
    run = await _run(stage=ChallengedStage(kind="test.stage"), max_revisions=2, third_on_call=_cancel_on_second)
    assert run.task.state is TaskState.CANCELLED
    assert run.agents["c"].calls == 2
    assert len(run.session.graph_final_flow_results) == 1


@pytest.mark.asyncio
async def test_failed_rerun_node_ends_failed_and_is_not_decision_evaluated() -> None:
    run = await _run(stage=ChallengedStage(kind="test.stage"), max_revisions=2, third_on_call=_fail_marker)
    assert run.task.state is TaskState.FAILED
    assert run.graph.nodes[2].status is ExecutionNodeStatus.FAILED
    assert len(run.observer.started) == 1
    assert len(run.session.graph_final_flow_results) == 1


@pytest.mark.asyncio
async def test_no_node_matching_judged_result_fails_closed_without_rerun() -> None:
    run = await _run(stage=ChallengedStage(kind="test.stage"), max_revisions=2, detach_final_node=True)
    assert run.task.state is TaskState.FAILED
    assert run.agents["c"].calls == 1
    results = run.session.graph_final_flow_results
    assert len(results) == 1
    assert results[0].host_action is DecisionFlowHostAction.BLOCK
    assert results[0].revision_decision.disposition is DecisionRevisionDisposition.ALLOWED


@pytest.mark.asyncio
async def test_execute_node_revision_restores_trace_port_when_setup_raises() -> None:
    registry = AgentRegistry()
    executor = GraphExecutor(registry)
    executor._execution_tree_recorder = object()  # noqa: SLF001
    sentinel = object()
    executor._runtime_diagnostic_trace_port = sentinel  # noqa: SLF001
    task = build_task_for_tests(seed="r2", tenant_id="t", user_id="u", message="m")
    node = ExecutionNode(node_id="n1", agent_id="a", capability="c")
    graph = ExecutionGraph(graph_id="g", task_id=task.task_id, nodes=[node])
    with pytest.raises(Exception):  # noqa: B017, PT011 - no active execution authority bound
        await executor.execute_node_revision(graph, task, node, runtime_diagnostic_trace_port=MagicMock())
    assert executor._runtime_diagnostic_trace_port is sentinel  # noqa: SLF001
