# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""A host-composed post-run governance binding reaches the orchestration loop (T-IGX-184-A)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from intergrax.agents.uaep_protocol import UAEPAgentWithResume
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.executed_step_collector import bind_step_collector, collect_executed_step
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.runtime.execution.environment_orchestration_materialization import (
    materialize_host_orchestration_backend,
)
from intergrax.runtime.execution.host_orchestration_loop_init_spec import (
    HostOrchestrationLoopInitSpec,
)
from intergrax.runtime.execution.host_task import (
    TaskBoundAgenticDelegate,
    task_result_from_agent_execution,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunGovernanceBinding,
)
from intergrax.runtime.nexus.tracing.sqlite_run_trace_store import SQLiteRunTraceStore
from intergrax.runtime.nexus.uaep.uaep_executor import UAEPExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.replay.policy import PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.sqlite_replay_store import SQLiteRunRecordStore
from intergrax.runtime.task.task import Task, TaskState
from intergrax.runtime.task.task_contract import VERDICT_APPROVE
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent

pytestmark = pytest.mark.unit


class _Service:
    def evaluate(self, *args: object, **kwargs: object) -> None:
        return None


class _RunRecordStore:
    def save(self, *args: object, **kwargs: object) -> None:
        return None


class _SpecCaptured(Exception):
    def __init__(self, spec: HostOrchestrationLoopInitSpec) -> None:
        super().__init__("spec captured")
        self.spec = spec


def _binding() -> PostRunGovernanceBinding:
    return PostRunGovernanceBinding(
        governance_service=_Service(),  # type: ignore[arg-type]
        run_record_store=_RunRecordStore(),  # type: ignore[arg-type]
        replay_policy_config=ExecutionPolicyConfig(),
    )


@pytest.mark.parametrize("binding", [None, _binding()])
def test_materialization_passes_the_binding_to_the_loop(
    binding: PostRunGovernanceBinding | None,
) -> None:
    spec = HostOrchestrationLoopInitSpec(production_mode=False, post_run_governance=binding)
    loop = materialize_host_orchestration_backend(AgentRegistry(), spec)._backend  # noqa: SLF001
    assert loop._post_run_governance is binding  # noqa: SLF001


@pytest.mark.parametrize("binding", [None, _binding()])
def test_harness_host_runtime_puts_the_binding_on_the_loop_spec(
    binding: PostRunGovernanceBinding | None,
) -> None:
    def _capture(_registry: object, spec: HostOrchestrationLoopInitSpec) -> None:
        raise _SpecCaptured(spec)

    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="t184.passthrough")
    manifest = ApplicationManifest.product(
        app_id="t184_passthrough",
        name="passthrough",
        route_prefix="/v1/t184",
        env_prefix="T184_",
        default_capability="none",
        agents=[],
    )
    registry = AgentRegistry()
    registry.register(NexusBasicHitlTestAgent())
    with patch(
        "intergrax.applications._shared.harness_host_runtime.materialize_host_orchestration_backend",
        side_effect=_capture,
    ):
        with pytest.raises(_SpecCaptured) as captured:
            build_harness_host_runtime(
                manifest,
                env,
                tenant_id="tenant-a",
                use_in_memory_trace=True,
                registry=registry,
                post_run_governance=binding,
            )
    assert captured.value.spec.post_run_governance is binding


@pytest.mark.parametrize("failure", [None, "post-run governance: blocked: ['x']"])
def test_direct_agent_terminal_point_applies_verdict_exactly_once(failure: str | None) -> None:
    calls: list[str] = []

    class _Verdict:
        def failure_reason(self, **kwargs: object) -> str | None:
            calls.append(str(kwargs["final_answer"]))
            return failure

    task = Task(tenant_id="tenant-a", user_id="user-a", message="m", agent_id="agent-a")
    result = task_result_from_agent_execution(
        task,
        run_id="run-a",
        execution_result=AgentExecutionResult(
            agent_id="agent-a",
            run_id="run-a",
            status=AgentExecutionStatus.COMPLETED,
            summary="answer",
            artifacts=[{"name": "answer"}],
            structured_data={"value": "answer"},
            evidence=[{"quote": "answer"}],
            warnings=["answer"],
            used_tools=["answer"],
            next_recommendations=["answer"],
        ),
    )
    delegate = TaskBoundAgenticDelegate(
        task, agent_engine=object(), agent_router=object(), post_run_governance=_Verdict()
    )

    governed = delegate._apply_post_run_governance(task, result, run_id="run-a", attempt_id="attempt-a", started_at=0.0)

    assert calls == ["answer"]
    if failure is None:
        assert governed is result
    else:
        assert governed.state is TaskState.FAILED
        assert governed.answer == ""
        assert governed.execution_result.summary == ""
        assert governed.execution_result.status is AgentExecutionStatus.FAILED
        assert failure in governed.execution_result.errors
        assert '"answer"' not in governed.model_dump_json().replace('"answer":""', "")


@pytest.mark.parametrize("resume_signal", ["human_approval", "resume_token"])
async def test_resumed_direct_run_is_refused_under_max_steps(tmp_path: Path, resume_signal: str) -> None:
    class _AllowService:
        def evaluate(self, **_: object) -> object:
            return SimpleNamespace(decision=SimpleNamespace(decision=PolicyDecisionType.ALLOW, reasons=[]))

    class _PausingEngine:
        status = AgentExecutionStatus.NEEDS_INPUT

        async def run_with_result(self, request: object) -> AgentExecutionResult:
            with collect_executed_step("step"):
                pass
            return AgentExecutionResult(agent_id="agent-a", run_id=run_id, status=self.status, summary="answer")

    run_id = mint_run_id()
    store = SQLiteRunRecordStore(str(tmp_path / "records.db"), tenant_id="tenant-a")
    task = Task(tenant_id="tenant-a", user_id="user-a", message="m", agent_id="agent-a")
    engine = _PausingEngine()
    delegate = TaskBoundAgenticDelegate(
        task,
        agent_engine=engine,
        agent_router=object(),
        post_run_governance=PostRunGovernanceBinding(_AllowService(), store, ExecutionPolicyConfig(max_steps=5)),
        trace_store=SQLiteRunTraceStore(tmp_path / "trace.db"),
    )
    identity = bind_active_execution_identity(run_id=run_id, attempt_id=mint_attempt_id())
    governance = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id="tenant-a", workspace_id="w", principal_id="u")
    )
    try:
        paused = await delegate.execute(object())
        if resume_signal == "human_approval":
            task.options.human.verdict = VERDICT_APPROVE
        else:
            task.options.long_running.resume_token = "resume-1"
        engine.status = AgentExecutionStatus.COMPLETED
        resumed = await delegate.execute(object())
    finally:
        reset_active_execution_governance_identity(governance)
        reset_active_execution_identity(identity)

    assert paused.execution_result.status is AgentExecutionStatus.NEEDS_INPUT
    assert resumed.state is TaskState.FAILED
    assert resumed.answer == ""
    assert resumed.execution_result.errors == ["post-run governance: resumed run cannot be judged by max_steps"]


async def test_resumed_uaep_step_is_counted_and_marks_the_run_resumed() -> None:
    agent = MagicMock(spec=UAEPAgentWithResume)
    agent.resume_step = AsyncMock(return_value=None)

    with bind_step_collector() as collector:
        await UAEPExecutor._execute_step_with_resume(MagicMock(), agent, SimpleNamespace(step_id="s1"), MagicMock(), {})

    assert [step.status for step in collector.steps] == ["finished"]
    assert collector.resumed is True
