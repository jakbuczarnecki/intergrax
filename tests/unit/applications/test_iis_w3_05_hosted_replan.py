# © Artur Czarnecki. All rights reserved.

"""IIS-W3-05 P1: on a composed host, an agent's revision request is admitted and the revised plan runs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from intergrax.agents.agent_contract import Agent
from intergrax.applications._shared import harness_host_runtime
from intergrax.applications._shared.host_orchestration_backend_spec_builder import (
    build_host_orchestration_loop_init_spec_from_environment,
)
from intergrax.applications._shared.task_control_wiring import build_reliability_task_enricher
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, PlanDelta
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.governed_execution_governance_evidence import (
    GovernanceDecisionEvidenceFact,
    GovernedExecutionEvaluationPoint,
)
from intergrax.contracts.policy_action import PolicyAction
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.runtime_policy import PolicyDecision
from intergrax.contracts.task_envelope import TaskEnvelope, routing_capability_from_envelope
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.execution.reasoning_tool_planning_composition import accepted_plan_ref
from intergrax.runtime.governance.governance_evidence_persistence import InMemoryGovernanceEvidencePersistence
from intergrax.runtime.governance.governance_evidence_recorder import GovernanceEvidenceRecorder
from intergrax.runtime.interactions.task_executor import HostTaskExecutionExecutor
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.planning.task_planner import PlanStep
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from testing_support.builder import FakeLLMAdapter, build_in_memory_session_manager

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_ADDED = "follow-up"


@dataclass
class _Seen:
    nodes: list[str] = field(default_factory=list)
    accepted_plans: list[bool] = field(default_factory=list)


_SEEN = _Seen()


class ReplanningAgent(Agent):
    """UAEP agent whose first node asks for one more plan step; only the model is a fake."""

    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="replanner",
            name="Replanner",
            description="asks for a plan revision",
            capabilities=["replan.pipeline"],
            max_steps=2,
        )

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return CapabilityMatchResult(
            matched=routing_capability_from_envelope(task) == "replan.pipeline",
            agent_id="replanner",
            matched_capabilities=["replan.pipeline"],
            score=1.0,
            rationale="replanning agent",
        )

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        raise NotImplementedError("executed through UAEP")

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="ok"),
            enable_rag=False,
            production_mode=False,
            tenant_id=request.tenant_id,
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        return [AgentStep(step_id="s1", step_name="work", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        return StepOutput(step_id=step.step_id, summary="worked")

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        assert ctx.request is not None
        metadata = ctx.request.metadata
        node_id = str(metadata["graph_node_id"])
        _SEEN.nodes.append(node_id)
        if node_id == _ADDED:
            return AgentDecision(type=AgentDecisionType.COMPLETE, reason="done")
        accepted = accepted_plan_ref(metadata)
        _SEEN.accepted_plans.append(accepted is not None)
        added = PlanStep(step_id=_ADDED, agent_id="replanner", capability="replan.pipeline", depends_on=[node_id])
        return AgentDecision(
            type=AgentDecisionType.MODIFY_PLAN,
            reason="one more step is needed",
            suggested_plan_delta=PlanDelta(
                description="add a follow-up",
                add_nodes=[added.model_dump(mode="json")],
                parent_plan_id=accepted.plan_id if accepted is not None else str(metadata["plan_id"]),
                parent_revision=accepted.revision if accepted is not None else 0,
            ),
        )


async def _run(
    tmp_path: Path,
    *,
    replan: bool,
    after_build: Callable[[], None] | None = None,
) -> TaskResult:
    """The host entry used by the application factories: task enricher, then host execution."""
    _SEEN.nodes.clear()
    _SEEN.accepted_plans.clear()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="hosted_replan.lab")
    env = env.model_copy(
        update={
            "orchestration_profile": env.orchestration_profile.model_copy(update={"allow_dynamic_replan": replan}),
        },
    )
    manifest = ApplicationManifest.lab(
        app_id="hosted_replan",
        name="Hosted Replan",
        route_prefix="/v1/hosted_replan",
        env_prefix="HOSTED_REPLAN_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    registry = AgentRegistry()
    registry.register(EchoAgent())
    registry.register(ReplanningAgent())
    runtime = harness_host_runtime.build_harness_host_runtime(
        manifest,
        env,
        registry=registry,
        tenant_id="tenant-replan",
        use_in_memory_trace=True,
        checkpoints_db_path=tmp_path / "checkpoints.db",
    )
    if after_build is not None:
        after_build()
    executor = HostTaskExecutionExecutor(runtime.execution, task_enricher=build_reliability_task_enricher(env))
    try:
        return await executor.execute(
            Task(
                tenant_id="tenant-replan",
                user_id="user-1",
                message="work",
                context=TaskContext(capability="replan.pipeline"),
            ),
        )
    finally:
        runtime.close()


async def test_an_admitted_revision_request_runs_the_revised_plan(tmp_path: Path) -> None:
    result = await _run(tmp_path, replan=True)

    assert result.state is TaskState.COMPLETED, result.summary
    assert _SEEN.accepted_plans == [True]
    assert _SEEN.nodes[-1] == _ADDED
    assert len(_SEEN.nodes) == 2


async def test_without_dynamic_replan_the_request_is_refused(tmp_path: Path) -> None:
    result = await _run(tmp_path, replan=False)

    assert result.state is TaskState.FAILED
    assert _ADDED not in _SEEN.nodes
    assert "MODIFY_PLAN_NOT_SUPPORTED" in result.model_dump_json()


async def test_runtime_policy_can_still_refuse_the_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refused: list[AgentDecisionType] = []

    def _refuse(self: RuntimePolicyEngine, decision: AgentDecision, *, context: object = None) -> PolicyDecision:
        refused.append(decision.type)
        return PolicyDecision(action=PolicyAction.DENY, reason="revision_forbidden", policy_rule_id="test.revision")

    result = await _run(
        tmp_path,
        replan=True,
        after_build=lambda: monkeypatch.setattr(RuntimePolicyEngine, "evaluate_decision", _refuse),
    )

    assert result.state is TaskState.FAILED
    assert AgentDecisionType.MODIFY_PLAN in refused
    assert _ADDED not in _SEEN.nodes
    assert "revision_forbidden" in result.model_dump_json()


@pytest.mark.parametrize("failing", [False, True], ids=["recorded", "persistence-fails"])
async def test_hosted_decisions_are_recorded_once_and_a_failed_record_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: bool,
) -> None:
    attempted: list[GovernanceDecisionEvidenceFact] = []

    class _Persistence(InMemoryGovernanceEvidencePersistence):
        def persist(self, fact: GovernanceDecisionEvidenceFact):
            attempted.append(fact)
            return super().persist(fact)

    recorder = GovernanceEvidenceRecorder(persistence=_Persistence(fail_on_persist=failing))

    def _with_recorder(*args, **kwargs):
        kwargs["governance_evidence_recorder"] = recorder
        return build_host_orchestration_loop_init_spec_from_environment(*args, **kwargs)

    monkeypatch.setattr(
        harness_host_runtime, "build_host_orchestration_loop_init_spec_from_environment", _with_recorder
    )

    result = await _run(tmp_path, replan=True)

    assert result.state is TaskState.COMPLETED
    assert _SEEN.nodes[-1] == _ADDED
    decisions = [fact for fact in attempted if fact.evaluation_point is GovernedExecutionEvaluationPoint.AGENT_DECISION]
    # One fact per agent decision: the revision request and the added node's completion.
    assert [fact.action for fact in decisions] == ["agent_decision:modify_plan", "agent_decision:complete"]
    assert len({fact.evidence_id for fact in decisions}) == 2
