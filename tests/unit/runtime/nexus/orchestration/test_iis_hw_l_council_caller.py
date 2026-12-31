# © Artur Czarnecki. All rights reserved.

"""IIS-W4-05 / IIS-W2-06: a run deliberates a conflicting alternative group, and only then."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.agents.authoring.base import IntergraxAgent
from intergrax.agents.authoring.step_outcome import StepOutcome
from intergrax.applications._shared.decision_wiring import compose_application_council
from intergrax.contracts.acp_metadata_keys import AcpMetadataKey, AcpStructuredDataKey
from intergrax.contracts.agent_contract_meta import AgentRiskLevel
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_run_enums import TerminalReason
from intergrax.contracts.agent_step_context import AgentStepContext
from intergrax.runtime.cancellation.coordinator import CancellationCoordinator
from intergrax.runtime.execution.active_decision_lifecycle_host import (
    bind_active_decision_lifecycle_host,
    reset_active_decision_lifecycle_host,
)
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.attempt_lifecycle import (
    AttemptLifecycleService,
    InMemoryAttemptLifecycleStore,
)
from intergrax.runtime.execution.budget.ledger import InMemoryExecutionBudgetLedger
from intergrax.runtime.execution.decision_lifecycle_host import CanonicalDecisionLifecycleHost
from intergrax.runtime.execution.execution_terminal import (
    ExecutionTerminalService,
    InMemoryExecutionTerminalStore,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.budget.budget_models import RunBudget
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.nexus.orchestration.graph_runner import (
    ALTERNATIVE_RESOLUTION_NODE_KEY,
    ALTERNATIVE_UNRESOLVED_ERROR,
    NexusGraphRunner,
    agent_result_position_key,
)
from intergrax.runtime.nexus.planning.plan_validator import (
    PLAN_ERROR_ALTERNATIVE_GROUP_CONSUMED,
    PLAN_ERROR_ALTERNATIVE_GROUP_COUNT,
    PLAN_ERROR_ALTERNATIVE_GROUP_CRITERIA,
    PLAN_ERROR_ALTERNATIVE_GROUP_DEPENDENCY,
    PLAN_ERROR_ALTERNATIVE_GROUP_NAME,
    PLAN_ERROR_ALTERNATIVE_GROUP_SIZE,
    validate_nexus_plan,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import TaskState
from intergrax.runtime.task.task_lifecycle import TaskLifecycle
from intergrax.runtime.task.task_trace import TaskTraceEmitter
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_task_for_tests,
)
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.runtime_event_metric_scope_for_tests import (
    open_runtime_event_metric_scope_for_tests,
)
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent
from tests.unit.runtime.execution.test_council_deliberation import _two_participant_strategy
from tests.unit.runtime.execution.test_iis_w4_05_disagreement import (
    _POLICY,
    _admit_all,
    _AgentAnalyzer,
    _AgentPort,
    _AgentSynthesizer,
)
from tests.unit.runtime.nexus.orchestration._decision_revision_stages import PassedStage
from tests.unit.runtime.nexus.orchestration.test_graph_runner_decision_revision_loop import _gate

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_PAUSED = object()


class _AnsweringAgent(UaepPipelineStubAgent):
    def __init__(self, *, agent_id: str, capability: str, answer: str) -> None:
        super().__init__(agent_id=agent_id, capability=capability)
        self._answer = answer

    async def run_step(self, step, ctx):  # type: ignore[override]
        out = await super().run_step(step, ctx)
        return out.model_copy(update={"summary": self._answer, "data": {"answer": self._answer}})


class _AcpAgent(IntergraxAgent):
    """Answers through the ACP session loop after ``steps`` steps."""

    agent_name = "Alternative ACP"
    agent_description = "Answers one question"
    risk_level = AgentRiskLevel.LOW
    max_steps = 5
    answer = ""
    finding = ""
    steps = 1

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(),
            production_mode=False,
            enable_rag=False,
            enable_websearch=False,
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    async def on_next_step(self, step_ctx: AgentStepContext) -> StepOutcome:
        if step_ctx.step_index + 1 < self.steps:
            return StepOutcome.continue_with(state_delta={"step": step_ctx.step_index})
        output: dict[str, object] = {"summary": self.answer}
        if self.finding:
            output["domain_summary"] = {"finding": self.finding}
        return StepOutcome.complete(output=output, terminal_reason=TerminalReason.GOAL_MET)


def _acp_agent(suffix: str, *, answer: str, finding: str, steps: int) -> _AcpAgent:
    declared = {
        "contract_id": f"agent_{suffix}",
        "capabilities": (f"cap.{suffix}",),
        "answer": answer,
        "finding": finding,
        "steps": steps,
    }
    return type(f"_AcpAgent_{suffix}", (_AcpAgent,), declared)()


def _council(*, answers: tuple[str, str], evidenced: str | None, choice: str):
    bound = compose_application_council(
        strategy=_two_participant_strategy(),
        work_port=_AgentPort(*answers),
        concurrent_work_policy=_POLICY,
        disagreement_analyzer=_AgentAnalyzer(evidenced),
        synthesizer=_AgentSynthesizer(choice),
        admit_evidence=_admit_all,
    )
    return AsyncMock(side_effect=bound)


def _plan(task_id: str, group: str | None) -> NexusPlan:
    return NexusPlan(
        task_id=task_id,
        classification="test",
        steps=[PlanStep(step_id=step_id, alternative_group=group) for step_id in ("n1", "n2")],
    )


async def _run(
    *,
    answers: tuple[str, str] = ("", ""),
    council=None,
    council_for=None,
    group: str | None = "diagnosis",
    acp_agents: tuple[_AcpAgent, _AcpAgent] | None = None,
) -> SimpleNamespace:
    registry = AgentRegistry()
    if acp_agents is None:
        for suffix, answer in zip(("a", "b"), answers, strict=True):
            registry.register(_AnsweringAgent(agent_id=f"agent_{suffix}", capability=f"cap.{suffix}", answer=answer))
    else:
        for agent in acp_agents:
            registry.register(agent)
    task = build_task_for_tests(seed="iis-hw-l", tenant_id="tenant", user_id="user", message="why?").model_copy(
        update={"state": TaskState.RUNNING},
    )
    if acp_agents is not None:
        task.metadata[AcpMetadataKey.SESSION_ENABLED] = True
    graph = ExecutionGraph(
        graph_id="graph_alt",
        task_id=task.task_id,
        nodes=[
            ExecutionNode(node_id="n1", agent_id="agent_a", capability="cap.a"),
            ExecutionNode(node_id="n2", agent_id="agent_b", capability="cap.b"),
        ],
    )
    hitl = MagicMock()
    hitl.run_before_human_pause = AsyncMock(return_value=_PAUSED)
    events = MagicMock()
    events.publish = AsyncMock()
    events.publish_from_task_state = AsyncMock()
    runner = NexusGraphRunner(
        registry=registry,
        graph_executor=GraphExecutor(registry),
        validation_engine=MagicMock(),
        composer=FinalResponseComposer(),
        hitl=hitl,
        events=events,
        finish_task=AsyncMock(),
        finalize_trace=AsyncMock(),
        maybe_checkpoint=AsyncMock(),
        attempt_lifecycle=AttemptLifecycleService(InMemoryAttemptLifecycleStore()),
        execution_terminal=ExecutionTerminalService(InMemoryExecutionTerminalStore()),
        decision_flow_gate=_gate(PassedStage(kind="test.stage"), max_revisions=0),
    )
    runner.council = council if council_for is None else council_for(task)
    metric_scope = open_runtime_event_metric_scope_for_tests(task_id=task.task_id, run_id="r")
    lifecycle_token = bind_active_decision_lifecycle_host(CanonicalDecisionLifecycleHost())
    governance_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id="tenant", workspace_id="ws-test", principal_id="user"),
    )
    try:
        with bound_graph_execution_context():
            outcome = await runner.run(
                task,
                plan=_plan(task.task_id, group),
                graph=graph,
                lifecycle=TaskLifecycle(),
                trace_emitter=MagicMock(spec=TaskTraceEmitter),
                runtime_event_metric_scope=metric_scope,
            )
    finally:
        reset_active_execution_governance_identity(governance_token)
        reset_active_decision_lifecycle_host(lifecycle_token)
        metric_scope.close()
    return SimpleNamespace(task=task, graph=graph, outcome=outcome, hitl=hitl, runner=runner)


def _record(run: SimpleNamespace) -> dict:
    return run.graph.nodes[0].metadata[ALTERNATIVE_RESOLUTION_NODE_KEY]


def _question(run: SimpleNamespace):
    return run.hitl.run_before_human_pause.await_args.kwargs["execution"].human_request


@pytest.mark.asyncio
async def test_resolved_conflict_passes_the_gate_and_keeps_both_results() -> None:
    council = _council(answers=("contain", "escalate"), evidenced="contain", choice="contain")

    run = await _run(answers=("restart", "rollback"), council=council)

    assert run.task.state is TaskState.COMPLETED
    assert council.await_count == 1
    assert run.hitl.run_before_human_pause.await_count == 0
    record = _record(run)
    assert record["outcome"] == "synthesized"
    assert record["answer"]["summary"] == "contain"
    summaries = [position["summary"] for position in record["disagreement"]["positions"]]
    assert any("restart" in item and "not a Council proposal" in item for item in summaries)
    assert any("rollback" in item and "not a Council proposal" in item for item in summaries)


@pytest.mark.asyncio
async def test_majority_without_evidence_escalates() -> None:
    council = _council(answers=("contain", "contain"), evidenced=None, choice="escalate")

    run = await _run(answers=("contain", "escalate"), council=council)

    assert run.outcome.early_result is _PAUSED
    assert run.task.state is not TaskState.COMPLETED
    assert _record(run)["outcome"] == "unresolved"


@pytest.mark.asyncio
async def test_deadlock_escalates_with_contrary_evidence_kept() -> None:
    council = _council(answers=("contain", "escalate"), evidenced="contain", choice="contain it later")

    run = await _run(answers=("restart", "rollback"), council=council)

    request = _question(run)
    assert request.request_id == "alternative-conflict:graph_alt:0:diagnosis"
    assert request.options == ["n1", "n2"]
    assert "persistent_disagreement" in request.prompt
    assert "ev-agent" in request.context_artifacts[0]
    assert "restart" in request.context_artifacts[0]
    assert "rollback" in request.context_artifacts[0]


@pytest.mark.asyncio
async def test_council_failure_is_not_acceptance() -> None:
    run = await _run(answers=("restart", "rollback"), council=AsyncMock(side_effect=RuntimeError("down")))

    assert run.outcome.early_result is _PAUSED
    assert "council_failed:RuntimeError" in _question(run).prompt


@pytest.mark.asyncio
async def test_exhausted_budget_leaves_the_conflict_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = InMemoryExecutionBudgetLedger(root_limits=RunBudget(max_cost_micros=0))
    monkeypatch.setattr(graph_runner, "peek_active_execution_budget", lambda: SimpleNamespace(ledger=ledger))
    council = _council(answers=("contain", "contain"), evidenced=None, choice="contain")

    run = await _run(answers=("restart", "rollback"), council=council)

    assert run.outcome.early_result is _PAUSED
    assert council.await_args.kwargs["budget_ledger"] is ledger
    assert "execution_budget_exhausted" in _question(run).prompt


@pytest.mark.asyncio
async def test_conflict_without_a_council_escalates_both_positions() -> None:
    run = await _run(answers=("restart", "rollback"))

    assert run.outcome.early_result is _PAUSED
    assert run.task.state is not TaskState.COMPLETED
    request = _question(run)
    assert "no_council_declared" in request.prompt
    assert "restart" in request.context_artifacts[0]
    assert "rollback" in request.context_artifacts[0]


@pytest.mark.asyncio
async def test_same_position_starts_no_council() -> None:
    council = AsyncMock()

    run = await _run(answers=("restart", "restart"), council=council)

    assert run.task.state is TaskState.COMPLETED
    assert council.await_count == 0
    assert _record(run)["outcome"] == "agreed"


@pytest.mark.asyncio
async def test_unrelated_parallel_nodes_are_left_alone() -> None:
    council = AsyncMock()

    run = await _run(answers=("totals", "narrative"), council=council, group=None)

    assert run.task.state is TaskState.COMPLETED
    assert council.await_count == 0
    assert all(ALTERNATIVE_RESOLUTION_NODE_KEY not in node.metadata for node in run.graph.nodes)


@pytest.mark.asyncio
async def test_cancel_during_the_council_ends_cancelled_without_a_question() -> None:
    def _cancelling(task):
        async def _call(**_kwargs):
            CancellationCoordinator.request(task, reason="stop")
            raise RuntimeError("stopped")

        return _call

    run = await _run(answers=("restart", "rollback"), council_for=_cancelling)

    assert run.task.state is TaskState.CANCELLED
    assert run.hitl.run_before_human_pause.await_count == 0


def _acp_pair(*, answer: str, findings: tuple[str, str]) -> tuple[_AcpAgent, _AcpAgent]:
    return (
        _acp_agent("a", answer=answer, finding=findings[0], steps=1),
        _acp_agent("b", answer=answer, finding=findings[1], steps=3),
    )


def _traces(run: SimpleNamespace) -> list[dict]:
    return [node.execution_result.structured_data[AcpStructuredDataKey.TRACE_SUMMARY] for node in run.graph.nodes]


@pytest.mark.asyncio
async def test_acp_answers_that_differ_only_in_run_telemetry_agree() -> None:
    council = AsyncMock()

    run = await _run(council=council, acp_agents=_acp_pair(answer="restart", findings=("disk", "disk")))

    first, second = _traces(run)
    assert first["total_steps"] != second["total_steps"]
    assert council.await_count == 0
    assert run.task.state is TaskState.COMPLETED
    assert _record(run)["outcome"] == "agreed"


@pytest.mark.asyncio
async def test_acp_domain_summary_difference_is_a_conflict() -> None:
    run = await _run(acp_agents=_acp_pair(answer="restart", findings=("disk", "network")))

    assert run.outcome.early_result is _PAUSED
    assert _record(run)["outcome"] == "unresolved"


@pytest.mark.asyncio
async def test_acp_result_with_only_runtime_data_has_no_position() -> None:
    run = await _run(acp_agents=_acp_pair(answer="", findings=("", "")))

    assert all(_traces(run))
    assert [agent_result_position_key(node.execution_result) for node in run.graph.nodes] == [None, None]
    # An empty answer fails structural validation, so it never reaches the group settlement.
    assert [node.metadata["node_validation_errors"] for node in run.graph.nodes] == [["empty summary"]] * 2
    assert run.task.state is TaskState.FAILED


def _finished_graph() -> ExecutionGraph:
    return ExecutionGraph(
        graph_id="graph_alt",
        task_id="task",
        nodes=[
            ExecutionNode(
                node_id=step_id,
                status=ExecutionNodeStatus.COMPLETED,
                execution_result=AgentExecutionResult(
                    agent_id=f"agent_{step_id}",
                    run_id="run",
                    status=AgentExecutionStatus.COMPLETED,
                    summary=answer,
                ),
            )
            for step_id, answer in (("n1", "restart"), ("n2", "rollback"))
        ],
    )


def _bare_task(*, snapshot: dict | None = None, answered: str | None = None, metadata: dict | None = None):
    checkpoint = None if snapshot is None else SimpleNamespace(graph_snapshot=snapshot)
    resolution = None if answered is None else SimpleNamespace(human_request_id=answered)
    return SimpleNamespace(
        metadata=metadata or {},
        runtime=SimpleNamespace(
            orchestration=SimpleNamespace(runtime_checkpoint=checkpoint),
            governance=SimpleNamespace(hitl_resolution=resolution),
        ),
    )


async def _resolve(task, graph: ExecutionGraph, council):
    runner = SimpleNamespace(council=council, decision_flow_gate=None)
    runner._deliberate_alternatives = NexusGraphRunner._deliberate_alternatives.__get__(runner)  # noqa: SLF001
    return await NexusGraphRunner._resolve_alternative_group(  # noqa: SLF001
        runner,
        task,
        _plan("task", "diagnosis"),
        graph,
    )


@pytest.mark.asyncio
async def test_cancelled_run_starts_no_council() -> None:
    council = AsyncMock()
    task = _bare_task()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(CancellationCoordinator, "is_requested", staticmethod(lambda _metadata: True))
        assert await _resolve(task, _finished_graph(), council) is None

    assert council.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [False, True])
async def test_resume_does_not_repeat_a_recorded_deliberation(answered: bool) -> None:
    first = _finished_graph()
    request = {"request_id": "alternative-conflict:graph_alt:0:diagnosis", "prompt": "Which answer?"}
    digests = {node.node_id: graph_runner._position_digest(node.execution_result) for node in first.nodes}  # noqa: SLF001
    for node in first.nodes:
        node.metadata[ALTERNATIVE_RESOLUTION_NODE_KEY] = {
            "plan_revision": 0,
            "members": ["n1", "n2"],
            "positions": digests,
            "outcome": "unresolved",
            "question": request,
        }
    restored = _finished_graph()
    for node in restored.nodes:
        node.status = ExecutionNodeStatus.SKIPPED
    council = AsyncMock()

    resolution = await _resolve(
        _bare_task(snapshot=first.model_dump(mode="json"), answered=request["request_id"] if answered else None),
        restored,
        council,
    )

    assert council.await_count == 0
    assert resolution.question.request_id == request["request_id"]
    assert resolution.answered is answered
    assert resolution.goal_replacements() == {"n1": None, "n2": None}
    assert ALTERNATIVE_UNRESOLVED_ERROR == "alternative_group_unresolved"


def _errors(*steps: PlanStep) -> str:
    return "\n".join(
        validate_nexus_plan(NexusPlan(task_id="t", classification="test", steps=list(steps)), AgentRegistry())
    )


def _step(step_id: str, group: str | None = "g", **fields) -> PlanStep:
    return PlanStep(step_id=step_id, alternative_group=group, **fields)


def test_a_well_formed_group_is_accepted() -> None:
    assert _errors(_step("a"), _step("b"), _step("c", None)) == ""


@pytest.mark.parametrize(
    ("steps", "code"),
    [
        ((_step("a", " "), _step("b", " ")), PLAN_ERROR_ALTERNATIVE_GROUP_NAME),
        ((_step("a"),), PLAN_ERROR_ALTERNATIVE_GROUP_SIZE),
        (tuple(_step(f"s{index}") for index in range(6)), PLAN_ERROR_ALTERNATIVE_GROUP_SIZE),
        ((_step("a"), _step("b"), _step("c", "h"), _step("d", "h")), PLAN_ERROR_ALTERNATIVE_GROUP_COUNT),
        (
            (_step("a"), _step("x", None, depends_on=["a"]), _step("b", depends_on=["x"])),
            PLAN_ERROR_ALTERNATIVE_GROUP_DEPENDENCY,
        ),
        ((_step("a", covers_criteria=["c1"]), _step("b")), PLAN_ERROR_ALTERNATIVE_GROUP_CRITERIA),
        ((_step("a"), _step("b"), _step("x", None, depends_on=["a"])), PLAN_ERROR_ALTERNATIVE_GROUP_CONSUMED),
    ],
)
def test_invalid_groups_are_refused_with_a_typed_code(steps: tuple[PlanStep, ...], code: str) -> None:
    assert code in _errors(*steps)


def test_plan_without_the_field_serializes_as_before() -> None:
    old = {"step_id": "a", "description": "d"}

    step = PlanStep.model_validate(old)

    assert "alternative_group" not in step.model_dump(mode="json")
    assert "alternative_group" not in step.model_dump_json()
    assert _step("a").model_dump(mode="json")["alternative_group"] == "g"
