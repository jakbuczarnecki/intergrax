# © Artur Czarnecki. All rights reserved.

"""ADR-DECISION-002: host-executed bounded revision at GRAPH_FINAL."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
from intergrax.contracts.acp_metadata_keys import AcpMetadataKey
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, HumanRequest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.decision_record import CandidateDecision, candidate_decision_ref
from intergrax.contracts.decision_resolution import DecisionResolution
from intergrax.contracts.decision_revision import (
    DecisionRevisionBrief,
    DecisionRevisionPolicyMismatchError,
    decision_revision_brief_from_metadata,
    decision_revision_policy,
)
from intergrax.contracts.decision_verification import (
    VerificationStageOutcome,
    VerificationStageRecord,
    validate_verification_finding_code,
    validate_verification_requirement_code,
    validate_verification_stage_kind,
    verification_challenge,
    verification_finding,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import VerificationStageExecutionClass
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.execution_identity import mint_attempt_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.decision_flow import (
    CanonicalDecisionFlowGate,
    DecisionFlowGateCapabilities,
    DecisionFlowHostAction,
    DecisionFlowRequest,
    DecisionFlowResult,
    DecisionFlowScope,
)
from intergrax.runtime.decision_flow_host import (
    agent_execution_decision_context,
    agent_execution_identity_seed,
)
from intergrax.runtime.execution.active_decision_lifecycle_host import (
    bind_active_decision_lifecycle_host,
    reset_active_decision_lifecycle_host,
)
from intergrax.runtime.execution.decision_lifecycle_host import CanonicalDecisionLifecycleHost
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.long_running.runtime_checkpoint import RuntimeCheckpoint
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.nexus.engine.runtime_state import RuntimeState
from intergrax.runtime.nexus.execution.execution_graph import (
    ExecutionGraph,
    ExecutionNode,
    ExecutionNodeStatus,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.orchestration.graph_decision_revision import (
    DECISION_VERIFICATION_EVENT_PAYLOAD_KEY,
    GraphDecisionExit,
    GraphDecisionRevisionHost,
)
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.registry import ToolRegistry
from intergrax.tools.tool_executor import ToolHandler
from pydantic import BaseModel
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_task_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
    tools_agent_make_contract,
)
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent
from tests.unit.runtime.test_decision_flow import _pipeline

pytestmark = pytest.mark.unit

_TOOL_ID = "jira.search_tasks"
_CAPABILITY = "cap.revision"
_SEED = "graph-decision-revision"


class _In(BaseModel):
    value: int = 1


class _Out(BaseModel):
    result: int


class _CountingHandler(ToolHandler[_In, _Out]):
    def __init__(self) -> None:
        self.calls = 0

    def execute(self, request: ToolExecutionRequest[_In]) -> _Out:
        self.calls += 1
        return _Out(result=self.calls)


class _ToolProducerAgent(UaepPipelineStubAgent):
    """UAEP producer that invokes a governed tool on every execution."""

    def __init__(
        self,
        handler: _CountingHandler,
        *,
        pause_on: int | None = None,
        on_execute: Callable[[int], None] | None = None,
    ) -> None:
        super().__init__(agent_id="producer", capability=_CAPABILITY)
        self._pause_on = pause_on
        self._on_execute = on_execute
        self.briefs: list[DecisionRevisionBrief | None] = []
        self._tools = ToolRegistry()
        self._tools.register(tools_agent_make_contract(_TOOL_ID, _In, _Out), handler)

    def get_contract(self) -> AgentContract:
        return super().get_contract().model_copy(update={"allowed_tools": [_TOOL_ID]})

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(),
            enable_rag=False,
            enable_websearch=False,
            production_mode=False,
            tenant_id=request.tenant_id,
            tool_registry=self._tools,
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        _ = context
        return [AgentStep(step_id="produce", step_name="produce", step_index=0, allowed_tools=[_TOOL_ID])]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        runtime_state = ctx.metadata["runtime_state"]
        assert isinstance(runtime_state, RuntimeState)
        self.briefs.append(decision_revision_brief_from_metadata(ctx.request.metadata))
        invoker = runtime_state.context.config.tool_invoker
        result = invoker.invoke(
            state=runtime_state,
            agent_id="producer",
            request=ToolExecutionRequest(
                run_id=runtime_state.run_id,
                step_id="produce_tool",
                tool_id=_TOOL_ID,
                input=_In(),
                idempotency_key="produce:tool",
            ),
        )
        assert result.success, result
        if self._on_execute is not None:
            self._on_execute(len(self.briefs))
        answer = f"answer-{len(self.briefs)}"
        return StepOutput(step_id=step.step_id, summary=answer, data={"answer": answer})

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        if self._pause_on == len(self.briefs):
            return AgentDecision(
                type=AgentDecisionType.REQUEST_HUMAN,
                reason="approval needed",
                human_request=HumanRequest(request_id="hr-revision", prompt="approve?"),
            )
        return super().decide_after_step(step, output, ctx)


@dataclass(slots=True)
class _ChallengeFirst:
    """Verification stage challenging the first ``challenges`` Decision Versions."""

    challenges: int
    on_verify: Callable[[int], None] | None = None
    kind: str = "test.stage"
    execution_class: VerificationStageExecutionClass = VerificationStageExecutionClass.DETERMINISTIC

    async def verify(
        self,
        candidate: CandidateDecision[AgentExecutionResult],
    ) -> VerificationStageRecord:
        if self.on_verify is not None:
            self.on_verify(candidate.identity.version.value)
        proposal_ref = candidate_decision_ref(candidate)
        stage = validate_verification_stage_kind(self.kind)
        if candidate.identity.version.value > self.challenges:
            return verification_stage_record(
                proposal_ref=proposal_ref,
                stage=stage,
                outcome=VerificationStageOutcome.PASSED,
            )
        return verification_stage_record(
            proposal_ref=proposal_ref,
            stage=stage,
            outcome=VerificationStageOutcome.CHALLENGED,
            challenge=verification_challenge(
                proposal_ref=proposal_ref,
                stage=stage,
                requirement_code=validate_verification_requirement_code("verification.test.requirement"),
                finding=verification_finding(
                    code=validate_verification_finding_code("verification.test.challenged"),
                    message="evidence missing",
                ),
            ),
        )


@dataclass(slots=True)
class _RecordingGate:
    inner: CanonicalDecisionFlowGate
    results: list[DecisionFlowResult] = field(default_factory=list)

    @property
    def capabilities(self) -> DecisionFlowGateCapabilities:
        return self.inner.capabilities

    def supports_scope(self, flow_scope: DecisionFlowScope) -> bool:
        return self.inner.supports_scope(flow_scope)

    async def evaluate(self, request: DecisionFlowRequest) -> DecisionFlowResult:
        result = await self.inner.evaluate(request)
        self.results.append(result)
        return result


def _gate(
    *,
    max_revisions: int,
    challenges: int,
    on_verify: Callable[[int], None] | None = None,
) -> _RecordingGate:
    return _RecordingGate(
        CanonicalDecisionFlowGate(
            capabilities=DecisionFlowGateCapabilities(
                verification_pipeline=_pipeline(
                    _ChallengeFirst(challenges=challenges, on_verify=on_verify),
                ),
                revision_policy=decision_revision_policy(max_revisions=max_revisions),
                scopes=frozenset({DecisionFlowScope.GRAPH_FINAL}),
            ),
        ),
    )


@dataclass(slots=True)
class _Run:
    result: TaskResult
    task: Task
    loop: NexusLoop
    agent: _ToolProducerAgent
    handler: _CountingHandler
    gate: _RecordingGate


async def _run(
    *,
    max_revisions: int,
    challenges: int,
    pause_on: int | None = None,
    cancel_on_execution: int | None = None,
    cancel_on_verification: int | None = None,
    checkpoint: RuntimeCheckpoint | None = None,
) -> _Run:
    task = build_task_for_tests(seed=_SEED, tenant_id="t1", user_id="u1", message="diagnose").model_copy(
        update={"context": TaskContext(capability=_CAPABILITY)},
    )
    if checkpoint is not None:
        task.runtime.orchestration.runtime_checkpoint = checkpoint

    # Imported here: importing the coordinator first trips a package import cycle.
    from intergrax.runtime.cancellation.coordinator import CancellationCoordinator

    def cancel_when(expected: int | None) -> Callable[[int], None]:
        def hook(number: int) -> None:
            if number == expected:
                CancellationCoordinator.request(task, reason="test")

        return hook

    handler = _CountingHandler()
    agent = _ToolProducerAgent(handler, pause_on=pause_on, on_execute=cancel_when(cancel_on_execution))
    registry = AgentRegistry()
    registry.register(agent)
    loop = NexusLoop(registry, production_mode=False)
    gate = _gate(
        max_revisions=max_revisions,
        challenges=challenges,
        on_verify=cancel_when(cancel_on_verification),
    )
    loop.apply_decision_flow_gate(gate)
    with canonical_governed_execution_scope(_SEED, governance_tenant_id="t1", governance_principal_id="u1"):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        host_token = bind_active_decision_lifecycle_host(CanonicalDecisionLifecycleHost())
        try:
            result = await loop.handle_task(task, run_id=canonical_run_id_for_tests(_SEED))
        finally:
            reset_active_decision_lifecycle_host(host_token)
            reset_active_execution_authority(token)
    return _Run(result=result, task=task, loop=loop, agent=agent, handler=handler, gate=gate)


def _decision_events(run: _Run) -> list[dict[str, object]]:
    return [
        event.payload[DECISION_VERIFICATION_EVENT_PAYLOAD_KEY]
        for event in run.loop.event_bus.history
        if DECISION_VERIFICATION_EVENT_PAYLOAD_KEY in event.payload
    ]


@pytest.mark.asyncio
async def test_challenged_producer_node_is_really_re_executed_with_tools() -> None:
    run = await _run(max_revisions=1, challenges=1)

    assert run.result.state is TaskState.COMPLETED
    assert run.handler.calls == 2
    assert len(run.agent.briefs) == 2
    assert run.agent.briefs[0] is None
    brief = run.agent.briefs[1]
    assert brief is not None
    assert brief.revision_number == 1
    assert brief.challenged_version == 1
    assert brief.challenges[0].requirement_code == "verification.test.requirement"
    assert brief.challenges[0].message == "evidence missing"
    first, second = run.gate.results
    assert second.accepted_decision is not None
    assert second.accepted_decision.identity.decision_id == first.candidate.identity.decision_id
    assert second.accepted_decision.identity.version.value == 2
    assert second.accepted_decision.lineage.parents == (first.candidate.lineage.current,)
    assert "answer-2" in run.result.answer


@pytest.mark.asyncio
async def test_verification_evidence_exposes_version_disposition_and_challenges() -> None:
    run = await _run(max_revisions=1, challenges=1)

    first, second = _decision_events(run)
    assert (first["version"], first["parent_version"], first["disposition"]) == (1, None, "challenged")
    assert (second["version"], second["parent_version"], second["disposition"]) == (2, 1, "passed")
    assert first["decision_id"] == second["decision_id"]
    assert first["challenges"][0]["requirement_code"] == "verification.test.requirement"
    assert second["challenges"] == []


@pytest.mark.asyncio
async def test_always_challenged_stops_after_exactly_the_budget_and_rejects() -> None:
    run = await _run(max_revisions=2, challenges=99)

    assert run.result.state is TaskState.FAILED
    assert run.handler.calls == 3
    assert [item.candidate.identity.version.value for item in run.gate.results] == [1, 2, 3]
    last = run.gate.results[-1]
    assert last.resolution_record is not None
    assert last.resolution_record.resolution is DecisionResolution.REJECTED
    carrier = run.task.runtime.orchestration.runtime_checkpoint
    assert carrier is None or carrier.decision_revision is None


@pytest.mark.asyncio
async def test_zero_budget_keeps_single_execution_and_publishes_no_revision_evidence() -> None:
    run = await _run(max_revisions=0, challenges=99)

    assert run.result.state is TaskState.FAILED
    assert run.handler.calls == 1
    assert len(run.gate.results) == 1
    assert _decision_events(run) == []


@pytest.mark.asyncio
async def test_cancellation_after_challenge_prevents_the_revision() -> None:
    run = await _run(max_revisions=1, challenges=1, cancel_on_verification=1)

    assert run.result.state is TaskState.CANCELLED
    assert run.handler.calls == 1


@pytest.mark.asyncio
async def test_cancellation_during_revision_stops_before_verification() -> None:
    run = await _run(max_revisions=2, challenges=99, cancel_on_execution=2)

    assert run.result.state is TaskState.CANCELLED
    assert run.handler.calls == 2
    assert len(run.gate.results) == 1


async def _paused_in_revision() -> tuple[_Run, RuntimeCheckpoint]:
    run = await _run(max_revisions=1, challenges=1, pause_on=2)
    assert run.result.state is TaskState.WAITING_FOR_HUMAN
    assert run.handler.calls == 2
    carrier = run.task.runtime.orchestration.runtime_checkpoint
    assert carrier is not None
    assert carrier.decision_revision is not None
    return run, RuntimeCheckpoint.model_validate(carrier.model_dump(mode="json"))


@pytest.mark.asyncio
async def test_resume_of_paused_revision_keeps_count_and_brief() -> None:
    paused, checkpoint = await _paused_in_revision()

    resumed = await _run(max_revisions=1, challenges=1, checkpoint=checkpoint)

    assert resumed.result.state is TaskState.COMPLETED
    assert resumed.handler.calls == 1
    brief = resumed.agent.briefs[0]
    assert brief is not None
    assert brief.revision_number == 1
    (only,) = resumed.gate.results
    assert only.candidate.identity.version.value == 2
    assert only.candidate.identity.decision_id == paused.gate.results[0].candidate.identity.decision_id


@pytest.mark.asyncio
async def test_resume_with_changed_ceiling_fails_closed() -> None:
    _, checkpoint = await _paused_in_revision()

    with pytest.raises(DecisionRevisionPolicyMismatchError):
        await _run(max_revisions=5, challenges=1, checkpoint=checkpoint)


class _NoRevisionExecutor:
    async def execute_revision_node(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("no node may be re-executed")


class _SilentEvents:
    async def publish_from_task_state(self, task: Task, **kwargs: object) -> None:
        _ = task, kwargs


def _node(node_id: str, execution: AgentExecutionResult) -> ExecutionNode:
    return ExecutionNode(
        node_id=node_id,
        status=ExecutionNodeStatus.COMPLETED,
        execution_result=execution,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["two_producers", "acp_session"])
async def test_not_re_runnable_producer_fails_closed(case: str) -> None:
    execution = AgentExecutionResult(
        agent_id="producer",
        run_id=canonical_run_id_for_tests(_SEED),
        status=AgentExecutionStatus.COMPLETED,
        summary="answer",
    )
    task = build_task_for_tests(seed=_SEED, tenant_id="t1", user_id="u1", message="diagnose")
    nodes = [_node("a", execution)]
    if case == "two_producers":
        nodes.append(_node("b", execution))
    else:
        task.metadata[AcpMetadataKey.SESSION_ENABLED] = True
    graph = ExecutionGraph(graph_id="graph", task_id=task.task_id, nodes=nodes)
    seed = agent_execution_identity_seed(
        context=agent_execution_decision_context(
            task_id=task.task_id,
            run_id=canonical_run_id_for_tests(_SEED),
            attempt_id=mint_attempt_id(),
            tenant_id="t1",
        ),
        namespace="graph.final",
        subject="graph",
    )
    host = GraphDecisionRevisionHost(
        gate=_gate(max_revisions=1, challenges=99),
        graph_executor=_NoRevisionExecutor(),
        events=_SilentEvents(),
        identity_seed=seed,
    )
    token = bind_active_decision_lifecycle_host(CanonicalDecisionLifecycleHost())
    try:
        outcome = await host.run(task, graph, executions=[execution], retry_records=[])
    finally:
        reset_active_decision_lifecycle_host(token)

    assert outcome.exit is GraphDecisionExit.DECIDED
    assert outcome.flow_result is not None
    assert outcome.flow_result.host_action is DecisionFlowHostAction.BLOCK
    assert outcome.flow_result.authority_reason == "decision_revision_required"
