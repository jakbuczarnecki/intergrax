# © Artur Czarnecki. All rights reserved.

"""EC-06 end to end: the strict post-run governance composition judges real Nexus loop runs."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.execution_identity import RunId, mint_run_id
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.runtime.execution.harness_task_execution_port import build_harness_root_task_execution_port
from intergrax.runtime.governance.history_policy_config import HistoryPolicyConfig
from intergrax.runtime.governance.post_run_governance_binding import PostRunGovernanceBinding
from intergrax.runtime.long_running.notification import LoggingNotificationAdapter
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.tracing.sqlite_run_trace_store import SQLiteRunTraceStore
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from testing_support.admitted_root_governance_identity import lab_admitted_root_governance_identity_for_task
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent, prepare_nexus_hitl_resume_task

from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_post_run_governance_composition import (
    StrictPostRunGovernancePaths,
    compose_strict_post_run_governance_binding,
)

pytestmark = pytest.mark.integration

_TENANT = "t1"
_BLOCKED = "post-run governance: blocked: ['Too many steps']"
_RESUMED = "post-run governance: resumed run cannot be judged by max_steps"


class _TwoStepAgent(NexusBasicHitlTestAgent):
    """Completes without a human gate after executing exactly two UAEP steps."""

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        time.sleep(0.2)
        return [AgentStep(step_id=name, step_name=name, step_index=i) for i, name in enumerate(("draft", "check"))]

    def decide_after_step(
        self,
        step: AgentStep,
        output: StepOutput | None,
        ctx: RuntimeExecutionContext,
    ) -> AgentDecision:
        kind = AgentDecisionType.COMPLETE if step.step_id == "check" else AgentDecisionType.CONTINUE
        return AgentDecision(type=kind, reason=step.step_id)


def _strict_loop(
    root: Path,
    agent: NexusBasicHitlTestAgent,
    *,
    max_steps: int,
    transform: Callable[[PostRunGovernanceBinding], PostRunGovernanceBinding] | None = None,
) -> tuple[Callable[..., object], PostRunGovernanceBinding, SQLiteTaskCheckpointStore]:
    paths = StrictPostRunGovernancePaths(
        trace_db_path=root / "trace.db",
        run_record_db_path=root / "records.db",
        metrics_db_path=root / "metrics.db",
    )
    binding = compose_strict_post_run_governance_binding(
        GovernedContractorBackendSettings(
            runtime_policy_bundle=ImmutableRuntimePolicyBundle(
                bundle_id="ec06-e2e", version="1", issued_at=datetime.now(UTC)
            )
        ),
        tenant_id=_TENANT,
        paths=paths,
        replay_policy_config=ExecutionPolicyConfig(max_steps=max_steps, block_on_breach=True),
        history_policy_config=HistoryPolicyConfig(),
    )
    if transform is not None:
        binding = transform(binding)
    registry = AgentRegistry()
    registry.register(agent)
    checkpoints = SQLiteTaskCheckpointStore(db_path=root / "ckpt.db")
    loop = NexusLoop(
        registry,
        checkpoint_store=checkpoints,
        notification_adapter=LoggingNotificationAdapter(),
        trace_store=SQLiteRunTraceStore(paths.trace_db_path),
        post_run_governance=binding,
        production_mode=False,
    )
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )
    return runner.run_task, binding, checkpoints


def _task(agent: NexusBasicHitlTestAgent, **fields: object) -> Task:
    return Task(
        tenant_id=_TENANT,
        user_id="u1",
        message="m",
        agent_id=agent.get_contract().id,
        context=TaskContext(capability="hitl.basic"),
        **fields,
    )


def _assert_refused(result: TaskResult, reason: str) -> None:
    assert result.state is TaskState.FAILED
    assert result.answer == ""
    assert result.execution_result is not None
    assert result.execution_result.errors == [reason]


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_steps", "refused"), [(2, False), (1, True)])
async def test_max_steps_judges_the_steps_the_loop_persisted(tmp_path: Path, max_steps: int, refused: bool) -> None:
    agent = _TwoStepAgent()
    run_task, binding, _checkpoints = _strict_loop(tmp_path, agent, max_steps=max_steps)
    run_id: RunId = mint_run_id()

    result = await run_task(_task(agent), run_id=run_id)

    if refused:
        _assert_refused(result, _BLOCKED)
    else:
        assert result.state is TaskState.COMPLETED, result
        assert result.answer.strip()
    # The record holds the verdict's input: the state the loop reached before governance ran.
    assert binding.run_record_store.get(_TENANT, run_id).status == "completed"


@pytest.mark.asyncio
async def test_resumed_run_is_refused_by_the_strict_composition(tmp_path: Path) -> None:
    agent = NexusBasicHitlTestAgent()
    run_task, _binding, checkpoints = _strict_loop(tmp_path, agent, max_steps=10)
    run_id = mint_run_id()
    first = _task(agent)
    first.options.long_running.enabled = True
    paused = await run_task(first, run_id=run_id)
    assert paused.state is TaskState.WAITING_FOR_HUMAN, paused
    checkpoint = checkpoints.get_latest(paused.task_id, _TENANT)
    resume = _task(agent, task_id=paused.task_id)
    prepare_nexus_hitl_resume_task(resume, loaded=checkpoint, run_id=run_id, human_approved=True)

    result = await run_task(resume, run_id=run_id, attempt_id=checkpoint.runtime.attempt_id)

    _assert_refused(result, _RESUMED)


@pytest.mark.asyncio
async def test_run_record_carries_the_real_run_start(tmp_path: Path) -> None:
    agent = _TwoStepAgent()
    run_task, binding, _checkpoints = _strict_loop(tmp_path, agent, max_steps=2)
    run_id: RunId = mint_run_id()
    before = time.time()

    await run_task(_task(agent), run_id=run_id)

    record = binding.run_record_store.get(_TENANT, run_id)
    assert before <= record.started_at
    assert record.finished_at - record.started_at >= 0.15


@pytest.mark.asyncio
async def test_blocked_uaep_run_ends_in_failure_without_terminal_success_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published: list[TaskState] = []
    original = NexusLoop._publish_terminal_runtime_event

    async def _record(self: NexusLoop, task: Task) -> None:
        published.append(task.state)
        return await original(self, task)

    monkeypatch.setattr(NexusLoop, "_publish_terminal_runtime_event", _record)
    agent = _TwoStepAgent()
    run_task, _binding, _checkpoints = _strict_loop(tmp_path, agent, max_steps=1)

    result = await run_task(_task(agent), run_id=mint_run_id())

    _assert_refused(result, _BLOCKED)
    assert published == [TaskState.FAILED]


class _OrderedStore:
    """Delegates to the real run record store and records the call order."""

    def __init__(self, inner: object, calls: list[str], *, fail_save: bool = False) -> None:
        self._inner = inner
        self._calls = calls
        self._fail_save = fail_save

    def save(self, tenant_id: str, record: object) -> None:
        self._calls.append("save")
        if self._fail_save:
            raise RuntimeError("save down")
        self._inner.save(tenant_id, record)  # type: ignore[attr-defined]

    def get(self, tenant_id: str, run_id: str) -> object:
        return self._inner.get(tenant_id, run_id)  # type: ignore[attr-defined]


class _OrderedService:
    """Delegates to the real governance service and records the call order."""

    def __init__(self, inner: object, calls: list[str], *, fail: bool = False) -> None:
        self._inner = inner
        self._calls = calls
        self._fail = fail

    def evaluate(self, tenant_id: str, run_id: str, agent_id: str) -> object:
        self._calls.append("evaluate")
        if self._fail:
            raise RuntimeError("evaluation down")
        return self._inner.evaluate(tenant_id, run_id, agent_id)  # type: ignore[attr-defined]


def _spy(
    calls: list[str], *, fail_save: bool = False, fail_evaluate: bool = False
) -> Callable[[PostRunGovernanceBinding], PostRunGovernanceBinding]:
    def _wrap(binding: PostRunGovernanceBinding) -> PostRunGovernanceBinding:
        return dataclasses.replace(
            binding,
            governance_service=_OrderedService(binding.governance_service, calls, fail=fail_evaluate),  # type: ignore[arg-type]
            run_record_store=_OrderedStore(binding.run_record_store, calls, fail_save=fail_save),  # type: ignore[arg-type]
        )

    return _wrap


def _record_terminal(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    original = NexusLoop._publish_terminal_runtime_event

    async def _record(self: NexusLoop, task: Task) -> None:
        calls.append(f"terminal:{task.state.value}")
        return await original(self, task)

    monkeypatch.setattr(NexusLoop, "_publish_terminal_runtime_event", _record)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_steps", "expected_terminal"),
    [(2, "terminal:completed"), (1, "terminal:failed")],
)
async def test_save_precedes_evaluate_and_both_precede_the_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_steps: int, expected_terminal: str
) -> None:
    calls: list[str] = []
    _record_terminal(monkeypatch, calls)
    agent = _TwoStepAgent()
    run_task, _binding, _checkpoints = _strict_loop(tmp_path, agent, max_steps=max_steps, transform=_spy(calls))

    await run_task(_task(agent), run_id=mint_run_id())

    assert calls == ["save", "evaluate", expected_terminal]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fail_save", "fail_evaluate", "reason", "expected_calls"),
    [
        (True, False, "post-run governance: run record save failed: RuntimeError", ["save"]),
        (False, True, "post-run governance: evaluation failed: RuntimeError", ["save", "evaluate"]),
    ],
)
async def test_failed_save_or_failed_evaluation_ends_in_terminal_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_save: bool,
    fail_evaluate: bool,
    reason: str,
    expected_calls: list[str],
) -> None:
    calls: list[str] = []
    _record_terminal(monkeypatch, calls)
    agent = _TwoStepAgent()
    run_task, _binding, _checkpoints = _strict_loop(
        tmp_path, agent, max_steps=2, transform=_spy(calls, fail_save=fail_save, fail_evaluate=fail_evaluate)
    )

    result = await run_task(_task(agent), run_id=mint_run_id())

    _assert_refused(result, reason)
    # A failed save never reaches evaluation; neither failure publishes a success event.
    assert calls == [*expected_calls, "terminal:failed"]


def test_two_governance_authorities_are_rejected_at_composition(tmp_path: Path) -> None:
    _run_task, binding, _checkpoints = _strict_loop(tmp_path, _TwoStepAgent(), max_steps=2)

    with pytest.raises(ValueError, match="not both"):
        NexusLoop(
            AgentRegistry(),
            governance_service=binding.governance_service,  # type: ignore[arg-type]
            post_run_governance=binding,
            production_mode=False,
        )


@pytest.mark.asyncio
async def test_unbound_default_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _record_terminal(monkeypatch, calls)
    agent = _TwoStepAgent()
    registry = AgentRegistry()
    registry.register(agent)
    loop = NexusLoop(
        registry,
        checkpoint_store=SQLiteTaskCheckpointStore(db_path=tmp_path / "ckpt.db"),
        notification_adapter=LoggingNotificationAdapter(),
        trace_store=SQLiteRunTraceStore(tmp_path / "trace.db"),
        production_mode=False,
    )
    runner = UnifiedTaskRunner(
        build_harness_root_task_execution_port(loop),
        admitted_governance_identity_for_task=lab_admitted_root_governance_identity_for_task,
    )

    result = await runner.run_task(_task(agent), run_id=mint_run_id())

    assert loop.post_run_governance is None
    assert result.state is TaskState.COMPLETED, result
    assert result.answer.strip()
    assert calls == ["terminal:completed"]
    # No run record store or metrics store exists without a binding.
    assert not (tmp_path / "records.db").exists()
    assert not (tmp_path / "metrics.db").exists()
