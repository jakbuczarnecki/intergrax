# © Artur Czarnecki. All rights reserved.

"""EC-06: fail-closed post-run governance binding (Nexus loop and UAEP path)."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.execution_guard import GovernanceEvaluation
from intergrax.runtime.governance.post_run_governance_binding import (
    PostRunGovernanceBinding,
    PostRunGovernanceBindingError,
)
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.nexus.uaep import UAEPExecutor
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.replay.policy import PolicyDecision, PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.sqlite_replay_store import SQLiteRunRecordStore
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import TaskState
from intergrax.runtime.task.task_trace import TaskTraceEmitter
from tests.unit.runtime.governance.test_g3b_governance_coverage import _UaepDenyBoundaryAgent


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
@pytest.mark.parametrize("rule", ["max_total_tokens", "max_llm_call_delta", "min_tool_calls", "max_steps"])
def test_rules_needing_replay_steps_are_rejected(store, rule) -> None:
    with pytest.raises(PostRunGovernanceBindingError, match=rule):
        PostRunGovernanceBinding(_Service(store), store, ExecutionPolicyConfig(**{rule: 1}))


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


async def _finish(loop: NexusLoop):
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
            answer="ok",
            executions=[],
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


class _Agent(_UaepDenyBoundaryAgent):
    def get_steps(self, context):
        _ = context
        return super().get_steps()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [PolicyDecisionType.ALLOW, PolicyDecisionType.BLOCK])
async def test_uaep_path_applies_the_same_verdict(store, decision) -> None:
    binding = _binding(store, decision=decision)
    executor = UAEPExecutor(event_bus=RuntimeEventBus(), post_run_governance=binding)
    run_id = mint_run_id()
    request = RuntimeRequest(
        tenant_id="t1",
        user_id="u1",
        session_id="s1",
        agent_id="uaep-deny-boundary",
        message="hi",
        task_id=mint_task_id(),
        run_id=run_id,
    )
    token = bind_active_execution_identity(
        run_id=run_id, attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    try:
        _answer, validation, _governance = await executor.execute(_Agent(), request)
    finally:
        reset_active_execution_identity(token)

    assert len(binding.governance_service.seen_status) == 1
    blocked = any("post-run governance: blocked" in error for error in validation.errors)
    assert blocked is (decision is PolicyDecisionType.BLOCK)
    if blocked:
        assert validation.valid is False
