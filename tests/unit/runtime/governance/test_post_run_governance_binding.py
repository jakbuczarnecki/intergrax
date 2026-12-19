# © Artur Czarnecki. All rights reserved.

"""EC-06: fail-closed post-run governance binding (Nexus loop and UAEP path)."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.agent_execution_result import (
    AgentExecutionResult,
    AgentExecutionStatus,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.sanctioned_external_work_operation import (
    META_SANCTIONED_MUTATION_OPERATION,
)
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.execution_guard import GovernanceEvaluation
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunFollowOnRefusal,
    PostRunGovernanceBinding,
    PostRunGovernanceBindingError,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.replay.policy import PolicyDecision, PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.sqlite_replay_store import SQLiteRunRecordStore
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.task_trace import TaskTraceEmitter


class _Service:
    def __init__(self, store, decision=PolicyDecisionType.ALLOW, error=None) -> None:
        self.store = store
        self.decision = decision
        self.error = error
        self.seen_status: list[str] = []

    def evaluate(self, tenant_id: str, run_id: str, agent_id: str):
        # Raises unless the run record was saved before evaluation.
        self.seen_status.append(self.store.get(tenant_id, run_id).status)
        if self.error is not None:
            raise self.error
        if self.decision is None:
            return None
        return GovernanceEvaluation(decision=PolicyDecision(self.decision, ["r"]), metrics=None, regression=None)


@pytest.fixture(autouse=True)
def _governance_identity():
    token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(tenant_id="t1", workspace_id="w1", principal_id="u1")
    )
    yield
    reset_active_execution_governance_identity(token)


@pytest.fixture
def store(tmp_path: Path):
    opened = SQLiteRunRecordStore(str(tmp_path / "runs.db"), tenant_id="t1")
    yield opened
    opened.close()


def _binding(store, **kwargs) -> PostRunGovernanceBinding:
    return PostRunGovernanceBinding(_Service(store, **kwargs), store, ExecutionPolicyConfig())


def _reason(binding: PostRunGovernanceBinding, **override) -> str | None:
    args = {
        "tenant_id": "t1",
        "run_id": mint_run_id(),
        "agent_id": "a1",
        "started_at": 1.0,
        "status": "completed",
        "final_answer": "ok",
    }
    args.update(override)
    token = bind_active_execution_identity(
        run_id=mint_run_id(), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    try:
        return binding.failure_reason(**args)
    finally:
        reset_active_execution_identity(token)


@pytest.mark.unit
def test_allow_saves_record_before_evaluation(store) -> None:
    binding = _binding(store)
    assert _reason(binding) is None
    assert binding.governance_service.seen_status == ["completed"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "override", "expected"),
    [
        ({"decision": PolicyDecisionType.BLOCK}, {}, "blocked"),
        ({"decision": None}, {}, "no verdict"),
        ({"error": RuntimeError("boom")}, {}, "evaluation failed"),
        ({}, {"tenant_id": "other"}, "run record save failed"),
        ({}, {"tenant_id": " "}, "blank tenant_id"),
        ({}, {"run_id": ""}, "blank run_id"),
        ({}, {"agent_id": ""}, "blank agent_id"),
    ],
)
def test_every_non_pass_is_a_failure(store, kwargs, override, expected) -> None:
    assert expected in _reason(_binding(store, **kwargs), **override)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rule", "value"),
    [
        ("max_total_tokens", 1),
        ("max_llm_call_delta", 1),
        ("min_tool_calls", 1),
        ("fail_on_answer_change", True),
    ],
)
def test_rules_needing_replay_steps_are_rejected(store, rule, value) -> None:
    with pytest.raises(PostRunGovernanceBindingError, match=rule):
        PostRunGovernanceBinding(_Service(store), store, ExecutionPolicyConfig(**{rule: value}))


@pytest.mark.parametrize(("recorded_steps", "refused"), [(0, True), (2, False)])
def test_max_steps_without_step_evidence_is_refused(store, recorded_steps, refused) -> None:
    binding = PostRunGovernanceBinding(_Service(store), store, ExecutionPolicyConfig(max_steps=5))

    failure = _reason(binding, record_run_trace=lambda: recorded_steps)

    assert (failure == "post-run governance: no step evidence for max_steps") is refused


@pytest.mark.unit
def test_config_subclass_with_artifact_rule_is_rejected(store) -> None:
    class _ArtifactRules(ExecutionPolicyConfig):
        pass

    with pytest.raises(PostRunGovernanceBindingError):
        PostRunGovernanceBinding(_Service(store), store, _ArtifactRules())


@pytest.mark.unit
def test_two_authorities_are_rejected(store) -> None:
    with pytest.raises(ValueError, match="not both"):
        NexusLoop(
            AgentRegistry(),
            governance_service=_Service(store),
            post_run_governance=_binding(store),
            production_mode=False,
        )


async def _finish(loop: NexusLoop, *, answer: str = "ok", executions=()):
    from testing_support.runtime_event_metric_scope_for_tests import (
        open_runtime_event_metric_scope_for_tests,
    )

    run_id, attempt_id, task_id = mint_run_id(), mint_attempt_id(), mint_task_id()
    task = Task(task_id=task_id, tenant_id="t1", user_id="u1", agent_id="a1", message="m")
    task.state = TaskState.COMPLETED
    token = bind_active_execution_identity(run_id=run_id, attempt_id=attempt_id, execution_id=mint_execution_id())
    scope = open_runtime_event_metric_scope_for_tests(task_id=task_id, run_id=run_id)
    try:
        result = await loop._finish_task(  # noqa: SLF001
            task,
            TaskTraceEmitter(run_id=run_id, attempt_id=attempt_id),
            answer=answer,
            executions=list(executions),
            validation=ValidationResult(valid=True),
            plan=None,
            retry_records=[],
            graph_id="g1",
            runtime_event_metric_scope=scope,
        )
    finally:
        scope.close()
        reset_active_execution_identity(token)
    return task, result


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "state"),
    [
        ({}, "completed"),
        ({"decision": PolicyDecisionType.BLOCK}, "failed"),
        ({"error": RuntimeError("boom")}, "failed"),
    ],
)
async def test_nexus_terminal_event_follows_verdict(store, kwargs, state) -> None:
    loop = NexusLoop(AgentRegistry(), post_run_governance=_binding(store, **kwargs), production_mode=False)
    published: list[str] = []
    original = loop._events.publish_terminal  # noqa: SLF001

    async def _record(task):
        event = await original(task)
        published.append(f"{task.state.value}:{event.event_type.value}")
        return event

    loop._events.publish_terminal = _record  # noqa: SLF001
    task, _result = await _finish(loop)

    assert task.state.value == state
    assert len(published) == 1
    assert published[0].startswith(f"{state}:")
    assert ("completed" in published[0]) is (state == "completed")


_LEAK = "LEAKED-AGENT-OUTPUT"


def _leaking_execution() -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id="a1",
        run_id="r1",
        status=AgentExecutionStatus.COMPLETED,
        summary=_LEAK,
        artifacts=[{"name": _LEAK}],
        structured_data={"value": _LEAK},
        evidence=[{"quote": _LEAK}],
        warnings=[_LEAK],
        errors=[_LEAK],
        used_tools=[_LEAK],
        next_recommendations=[_LEAK],
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_blocked_nexus_result_carries_no_agent_output(store) -> None:
    binding = _binding(store, decision=PolicyDecisionType.BLOCK)
    loop = NexusLoop(AgentRegistry(), post_run_governance=binding, production_mode=False)

    _task, result = await _finish(loop, answer=_LEAK, executions=[_leaking_execution()])

    assert result.state is TaskState.FAILED
    assert result.execution_result is not None
    assert result.execution_result.status is AgentExecutionStatus.FAILED
    assert _LEAK not in result.model_dump_json()


def test_only_acceptance_is_refused_when_the_record_exists_or_cannot_be_read() -> None:
    class _Store:
        error: Exception | None = LookupError("missing")

        def save(self, *args: object) -> None:
            return None

        def get(self, tenant_id: str, run_id: str) -> object:
            if self.error is not None:
                raise self.error
            return object()

    store = _Store()
    binding = PostRunGovernanceBinding(_Service(store), store, ExecutionPolicyConfig())  # type: ignore[arg-type]

    def _refusal(operation: str | None) -> PostRunFollowOnRefusal | None:
        metadata = {} if operation is None else {META_SANCTIONED_MUTATION_OPERATION: operation}
        task = Task(tenant_id="t", user_id="u", message="m", metadata=metadata)
        return binding.follow_on_refusal(task, run_id="r")

    assert _refusal("accept_quote") is None
    store.error = None
    assert _refusal("accept_quote") is PostRunFollowOnRefusal.RUN_ALREADY_RECORDED
    for operation in ("cancel", "create", "unknown", None):
        assert _refusal(operation) is None
    store.error = OSError("unreadable")
    assert _refusal("accept_quote") is PostRunFollowOnRefusal.RUN_RECORD_UNREADABLE
    assert _refusal("cancel") is None
