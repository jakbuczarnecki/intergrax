# © Artur Czarnecki. All rights reserved.

"""A host opts into the Council through the shared composition; none by default (IIS-W4-05)."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.decision_wiring import ApplicationCouncil, compose_application_council
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime, build_harness_host_runtime
from intergrax.applications._shared.profile_resolution.execution_pinning import (
    pin_effective_profile_revision_for_execution,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.artifact_ref import ArtifactClass, ArtifactProvenance
from intergrax.contracts.council_strategy import CouncilResolutionDisposition
from intergrax.contracts.execution_identity import (
    mint_run_id,
    mint_task_id,
    peek_active_execution_id,
    peek_active_execution_identity,
    peek_active_parent_execution_id,
    require_active_execution_id,
)
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.llm.messages import ChatMessage
from intergrax.llm_adapters._shared.adapter_response_builders import build_adapter_response
from intergrax.llm_adapters.contracts.adapter_response import LLMAdapterResponse
from intergrax.llm_adapters.contracts.structured_result import LLMStructuredResult
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.artifact_receipt_composition import artifact_evidence_admission
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.governance.active_execution_governance_identity import (
    peek_active_execution_governance_identity,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.artifacts.execution_lineage import active_artifact_lineage
from intergrax.runtime.nexus.artifacts.models import Artifact
from intergrax.runtime.nexus.artifacts.sqlite_artifact_store import SQLiteArtifactStore
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.orchestration.graph_runner import ALTERNATIVE_UNRESOLVED_ERROR
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.task_contract import TaskExecutionOptions, TaskLongRunningOptions
from testing_support.builder import FakeLLMAdapter
from testing_support.graph_execution_context import bound_graph_execution_context
from testing_support.inference_governance_wiring import (
    bind_test_inference_governance_identity,
    reset_test_inference_governance_identity,
)
from testing_support.nexus_hitl_test_agent import prepare_nexus_hitl_resume_task
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent
from tests.unit.runtime.execution.test_council_deliberation import (
    _deliberation_input,
    _two_participant_strategy,
)

from echo.echo_agent import EchoAgent
from signoff_probe.signoff_probe_agent import SignoffProbeAgent

pytestmark = pytest.mark.unit


class _AnsweringAdapter(FakeLLMAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def supports_structured_output(self) -> bool:
        return True

    def generate_structured(self, messages: Sequence[ChatMessage], output_model: type, **kwargs: object) -> object:
        self.calls += 1
        scripted = output_model.model_validate({"answer": "contain", "cited_evidence": []})
        return FakeLLMAdapter(fake_structured_data=scripted).generate_structured(messages, output_model)


@pytest.fixture(autouse=True)
def _stub_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from testing_support.application_environment_test_support import stub_environment_llm_adapter

    stub_environment_llm_adapter(monkeypatch)


def _declared_councils(monkeypatch: pytest.MonkeyPatch, council: ApplicationCouncil | None) -> list[ApplicationCouncil]:
    declared: list[ApplicationCouncil] = []
    monkeypatch.setattr(NexusLoop, "apply_graph_council", lambda self, value: declared.append(value))
    manifest = ApplicationManifest.lab(
        app_id="council_host",
        name="Council Host",
        route_prefix="/v1/council_host",
        env_prefix="COUNCIL_HOST_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    runtime = build_harness_host_runtime(
        manifest,
        ApplicationEnvironmentProfile.lab_defaults(profile_id="council_host"),
        tenant_id="tenant-a",
        use_in_memory_trace=True,
        council=council,
    )
    runtime.close()
    return declared


def test_no_council_unless_the_host_configures_one(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _declared_councils(monkeypatch, None) == []


def test_a_configured_council_reaches_the_plan_graph(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    council = compose_application_council(
        strategy=MagicMock(),
        work_port=MagicMock(),
        concurrent_work_policy=MagicMock(),
        disagreement_analyzer=MagicMock(),
        synthesizer=MagicMock(),
        admit_evidence=artifact_evidence_admission(SQLiteArtifactStore(tmp_path / "artifacts.sqlite")),
    )

    assert _declared_councils(monkeypatch, council) == [council]


def _host_with_strategy(tmp_path: Path, **council_options: object) -> HarnessHostRuntime:
    return build_harness_host_runtime(
        ApplicationManifest.lab(
            app_id="council_host",
            name="Council Host",
            route_prefix="/v1/council_host",
            env_prefix="COUNCIL_HOST_",
            agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        ),
        ApplicationEnvironmentProfile.lab_defaults(profile_id="council_host"),
        tenant_id="tenant-a",
        trace_db_path=tmp_path / "trace.sqlite",
        runtime_events_db_path=tmp_path / "events.sqlite",
        **council_options,
    )


@pytest.mark.asyncio
async def test_a_host_declares_a_working_council_from_a_strategy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    declared: list[ApplicationCouncil] = []
    monkeypatch.setattr(NexusLoop, "apply_graph_council", lambda self, value: declared.append(value))
    adapter = _AnsweringAdapter()

    runtime = _host_with_strategy(tmp_path, council_strategy=_two_participant_strategy(), llm_adapter=adapter)
    token = bind_test_inference_governance_identity()
    try:
        with bound_graph_execution_context():
            # A host run pins its root; a participant inherits that pin.
            assert runtime.effective_profile_revision is not None
            assert runtime.effective_profile_pinning_store is not None
            pin_effective_profile_revision_for_execution(
                revision=runtime.effective_profile_revision,
                tenant_id="tenant-a",
                execution_id=require_active_execution_id(),
                pinning_store=runtime.effective_profile_pinning_store,
            )
            result = await declared[0](
                deliberation_input=replace(_deliberation_input(), output_type=AgentExecutionResult),
            )
    finally:
        reset_test_inference_governance_identity(token)
        runtime.close()

    assert result.disposition == CouncilResolutionDisposition.SYNTHESIZED
    assert adapter.calls == 2


@pytest.mark.parametrize(
    "council_options",
    [
        {"council_strategy": _two_participant_strategy()},
        {"council_escalation_authority": "incident commander"},
        {"council_strategy": _two_participant_strategy(), "llm_adapter": FakeLLMAdapter()},
    ],
    ids=["no_adapter", "option_without_strategy", "no_structured_output"],
)
def test_a_council_the_host_cannot_run_is_refused(tmp_path: Path, council_options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="(?i)council"):
        _host_with_strategy(tmp_path, **council_options).close()


_MAX_LLM_CALLS = 20
_MAX_TOTAL_TOKENS = 100_000
_PARTICIPANT_TOKENS = 1_000


@dataclass(frozen=True)
class _ExecutionSeen:
    run_and_attempt: tuple[str, str] | None
    execution_id: str | None
    parent_execution_id: str | None
    tenant_id: str | None


def _execution_seen() -> _ExecutionSeen:
    governance = peek_active_execution_governance_identity()
    return _ExecutionSeen(
        peek_active_execution_identity(),
        peek_active_execution_id(),
        peek_active_parent_execution_id(),
        None if governance is None else governance.tenant_id,
    )


_COUNCIL_STEPS = (("echo", "echo.basic"), ("signoff_probe", "signoff.probe"))


class _HostRunAdapter(FakeLLMAdapter):
    """Plans the given steps and answers the Council participants by role."""

    def __init__(
        self,
        *,
        architect: str,
        other: str,
        steps: Sequence[tuple[str, str]] = _COUNCIL_STEPS,
        group: str | None = "diagnosis",
        architect_cites_evidence: bool = False,
    ) -> None:
        super().__init__()
        self._answers = (architect, other)
        self._steps = tuple(steps)
        self._group = group
        self._architect_cites_evidence = architect_cites_evidence
        self.planner_calls: list[_ExecutionSeen] = []
        self.participant_calls: list[_ExecutionSeen] = []
        self.ledger: ExecutionBudgetLedger | None = None

    def supports_structured_output(self) -> bool:
        return True

    def generate_messages(self, messages: Sequence[ChatMessage], **kwargs: object) -> LLMAdapterResponse:
        # The engine planner's only call; left unmetered so the budget below is the participants' alone.
        self.planner_calls.append(_execution_seen())
        steps = [
            {"agent_id": agent_id, "capability": capability, "alternative_group": self._group}
            for agent_id, capability in self._steps
        ]
        return build_adapter_response(content=json.dumps({"steps": steps}))

    def generate_structured(
        self,
        messages: Sequence[ChatMessage],
        output_model: type,
        *,
        run_id: str | None = None,
        **kwargs: object,
    ) -> LLMStructuredResult[object]:
        self.participant_calls.append(_execution_seen())
        budget = peek_active_execution_budget()
        assert budget is not None
        self.ledger = budget.ledger
        call = self.usage.begin_call(run_id=run_id)
        self.usage.end_call(call, input_tokens=_PARTICIPANT_TOKENS, output_tokens=0, success=True)
        architect = "architect" in messages[0].content
        cited: list[str] = []
        if architect and self._architect_cites_evidence:
            cited = re.findall(r"sha256:[0-9a-f]+", " ".join(message.content for message in messages))
        parsed = output_model.model_validate({"answer": self._answers[0 if architect else 1], "cited_evidence": cited})
        return LLMStructuredResult(parsed=parsed, response=build_adapter_response(content=""))


_DEFAULT_BINDINGS = (
    AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"]),
    AgentBinding.mount(SignoffProbeAgent, contract_id="signoff_probe", capabilities=["signoff.probe"]),
)


def _planned_host(
    tmp_path: Path,
    adapter: _HostRunAdapter,
    *,
    bindings: Sequence[AgentBinding] = _DEFAULT_BINDINGS,
    **host_options: object,
) -> HarnessHostRuntime:
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="council_host")
    environment = environment.model_copy(
        update={
            "orchestration_profile": environment.orchestration_profile.model_copy(update={"planner_kind": "engine"}),
            "cost_profile": environment.cost_profile.model_copy(
                update={"max_llm_calls": _MAX_LLM_CALLS, "max_total_tokens": _MAX_TOTAL_TOKENS},
            ),
        },
    )
    return build_harness_host_runtime(
        ApplicationManifest.lab(
            app_id="council_host",
            name="Council Host",
            route_prefix="/v1/council_host",
            env_prefix="COUNCIL_HOST_",
            agents=list(bindings),
        ),
        environment,
        tenant_id="tenant-a",
        trace_db_path=tmp_path / "trace.sqlite",
        runtime_events_db_path=tmp_path / "events.sqlite",
        llm_adapter=adapter,
        **host_options,
    )


def _pipeline_task(**updates: object) -> Task:
    task = Task(
        task_id=mint_task_id(),
        tenant_id="tenant-a",
        user_id="user-1",
        message="why did the service fail?",
        context=TaskContext(capability="council.pipeline"),
    )
    return task.model_copy(update=updates)


async def _full_host_run(tmp_path: Path, adapter: _HostRunAdapter, **host_options: object) -> TaskResult:
    runtime = _planned_host(tmp_path, adapter, council_strategy=_two_participant_strategy(), **host_options)
    try:
        return await runtime.execution.execute(_pipeline_task())
    finally:
        runtime.close()


def _assert_participants_are_children_of_the_run(adapter: _HostRunAdapter, result: TaskResult) -> None:
    [planner] = adapter.planner_calls
    assert planner.run_and_attempt is not None
    assert planner.run_and_attempt[0] == result.run_id
    assert len(adapter.participant_calls) == 2
    assert len({call.execution_id for call in adapter.participant_calls}) == 2
    for call in adapter.participant_calls:
        assert call.run_and_attempt == planner.run_and_attempt
        assert call.parent_execution_id == planner.execution_id
        assert call.execution_id != planner.execution_id
        assert call.tenant_id == "tenant-a"
    assert adapter.ledger is not None
    remaining = adapter.ledger.snapshot_root_available()
    assert remaining.max_llm_calls == _MAX_LLM_CALLS - 2
    assert remaining.max_total_tokens == _MAX_TOTAL_TOKENS - 2 * _PARTICIPANT_TOKENS


@pytest.mark.asyncio
async def test_a_host_run_ends_with_the_position_its_declared_council_chose(tmp_path: Path) -> None:
    adapter = _HostRunAdapter(architect="contain", other="contain")

    result = await _full_host_run(tmp_path, adapter)

    assert result.state is TaskState.COMPLETED
    # Neither step agent says this: only the Council can have answered.
    assert result.answer == "contain"
    _assert_participants_are_children_of_the_run(adapter, result)


@pytest.mark.asyncio
async def test_a_host_run_with_a_conflicting_council_waits_for_a_human(tmp_path: Path) -> None:
    adapter = _HostRunAdapter(architect="contain", other="escalate")

    result = await _full_host_run(tmp_path, adapter)

    assert result.state is TaskState.WAITING_FOR_HUMAN
    assert result.execution_result is not None
    assert result.execution_result.status is AgentExecutionStatus.NEEDS_INPUT
    assert result.execution_result.human_request is not None
    assert result.execution_result.human_request.options == ["llm_step_1", "llm_step_2"]
    assert "persistent_disagreement" in result.answer
    assert "contain" not in result.answer and "escalate" not in result.answer
    _assert_participants_are_children_of_the_run(adapter, result)


class _ArtifactProducingAgent(UaepPipelineStubAgent, EchoAgent):
    """Echo roster agent that answers ``restart`` and leaves one artifact of the run behind."""

    def __init__(self, store: SQLiteArtifactStore) -> None:
        super().__init__(agent_id="echo", capability="echo.basic")
        self._store = store

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        assert ctx.request is not None
        self._store.put(
            Artifact(
                tenant_id="tenant-a",
                artifact_id="ledger",
                run_id=ctx.run_id,
                step_id=None,
                kind="tool_output",
                mime_type="text/plain",
                created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
                data=b"ledger",
                size_bytes=6,
                artifact_class=ArtifactClass.TOOL_OUTPUT,
                producer=ArtifactProvenance(created_by_agent_id="echo", created_by_tool_id="report.build"),
                lineage=active_artifact_lineage(run_id=ctx.run_id, task_id=str(ctx.request.task_id)),
            )
        )
        return StepOutput(step_id=step.step_id, summary="restart", data={"answer": "restart"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("admits", "expected_state"),
    [(True, TaskState.COMPLETED), (False, TaskState.WAITING_FOR_HUMAN)],
    ids=["one_position_evidenced", "evidence_not_admitted"],
)
async def test_a_host_run_takes_the_only_evidenced_position(
    tmp_path: Path,
    admits: bool,
    expected_state: TaskState,
) -> None:
    store = SQLiteArtifactStore(tmp_path / "artifacts.sqlite")
    producing = AgentBinding.mount(
        EchoAgent,
        contract_id="echo",
        capabilities=["echo.basic"],
        factory=lambda _context, _binding: _ArtifactProducingAgent(store),
    )
    adapter = _HostRunAdapter(architect="contain", other="escalate", architect_cites_evidence=True)

    result = await _full_host_run(
        tmp_path,
        adapter,
        bindings=(producing, _DEFAULT_BINDINGS[1]),
        artifact_store=store,
        council_evidence_admission=artifact_evidence_admission(store) if admits else None,
    )

    assert result.state is expected_state
    assert (result.answer == "contain") is admits


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False], ids=["approve", "reject"])
async def test_a_resumed_conflict_takes_no_position_and_does_not_succeed(tmp_path: Path, approved: bool) -> None:
    adapter = _HostRunAdapter(architect="contain", other="escalate")
    store = SQLiteTaskCheckpointStore(db_path=tmp_path / "pause.sqlite")
    options = TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True, notify_channel="log"))
    task = _pipeline_task(options=options)
    run_id = mint_run_id()
    runtime = _planned_host(
        tmp_path,
        adapter,
        council_strategy=_two_participant_strategy(),
        checkpoint_store=store,
    )
    try:
        paused = await runtime.execution.execute(task, run_id=run_id)
        assert paused.state is TaskState.WAITING_FOR_HUMAN
        checkpoint = store.get_latest(paused.task_id, "tenant-a")
        assert checkpoint is not None and checkpoint.runtime is not None
        token = paused.summary.resume_token
        resume = _pipeline_task(
            task_id=paused.task_id,
            options=TaskExecutionOptions(long_running=TaskLongRunningOptions(enabled=True, resume_token=token)),
        )
        prepare_nexus_hitl_resume_task(
            resume, loaded=checkpoint, run_id=run_id, human_approved=approved, human_rejected=not approved
        )
        resumed = await runtime.execution.execute(
            resume,
            run_id=run_id,
            attempt_id=checkpoint.runtime.attempt_id,
            resume_checkpoint=checkpoint,
        )
    finally:
        runtime.close()

    assert resumed.state is TaskState.FAILED
    assert resumed.summary.validation.errors == [ALTERNATIVE_UNRESOLVED_ERROR if approved else "human rejected"]
    assert "contain" not in resumed.answer and "escalate" not in resumed.answer
    assert len(adapter.participant_calls) == 2
