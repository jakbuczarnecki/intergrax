# © Artur Czarnecki. All rights reserved.

"""Bounded repair of invalid Nexus plans in the planning phase (IIS-W3-02)."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import pytest
from intergrax.contracts.execution_identity import (
    ActiveExecutionIdentity,
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.contracts.run_budget import RunBudget
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
)
from intergrax.runtime.nexus.orchestration.planning_runner import NexusPlanningRunner
from intergrax.runtime.nexus.planning.nexus_llm_plan_builder import build_nexus_plan_from_llm
from intergrax.runtime.nexus.planning.plan_loop_models import (
    PLAN_ACCEPTED_GOAL_METADATA_KEY,
    PLAN_REPAIR_HISTORY_METADATA_KEY,
    PLAN_REPAIR_REQUEST_METADATA_KEY,
    PLAN_REPAIR_SUPPORTED_METADATA_KEY,
)
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep, TaskPlanner
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import FakeLLMAdapter

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SCOPE = ActiveExecutionGovernanceIdentity(tenant_id="t", workspace_id="w", principal_id="u")


class _ScriptedLLM(FakeLLMAdapter):
    """Returns the scripted responses in order, repeating the last one."""

    def __init__(self, *responses: str) -> None:
        super().__init__(fixed_text=responses[-1])
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate_messages(self, messages, *, temperature=None, max_tokens=None, run_id=None):
        response = super().generate_messages(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            run_id=run_id,
        )
        text = self._responses[min(len(self.prompts), len(self._responses) - 1)]
        self.prompts.append(messages[-1].content)
        return replace(response, content=text)


class _LlmPlanner:
    def __init__(self, llm: _ScriptedLLM) -> None:
        self._llm = llm

    def plan(self, task, registry):
        return build_nexus_plan_from_llm(task, registry, self._llm, fallback=TaskPlanner())


class _DeterministicInvalidPlanner:
    def __init__(self) -> None:
        self.calls = 0

    def plan(self, task, registry):
        self.calls += 1
        return NexusPlan(
            task_id=task.task_id,
            classification="",
            steps=[PlanStep(step_id="s1", agent_id="ghost")],
        )


class _PolicySequence:
    def __init__(self, *actions: PolicyAction) -> None:
        self._actions = list(actions)
        self.calls = 0

    def evaluate_pre_llm(self, **_kwargs: object) -> PolicyDecision:
        action = self._actions[min(self.calls, len(self._actions) - 1)]
        self.calls += 1
        return PolicyDecision(action=action, reason="pre_model_denied", policy_rule_id="test.repair")


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return registry


def _llm_json(registry: AgentRegistry, *, depends_on: list[str]) -> str:
    agent_id = registry.list_agent_ids()[0]
    return json.dumps({"steps": [{"agent_id": agent_id, "description": "step", "depends_on": depends_on}]})


def _task(**overrides) -> Task:
    values: dict[str, object] = {"tenant_id": "t", "user_id": "u", "message": "hi", "context": TaskContext()}
    values.update(overrides)
    return Task(**values)


def _runner(planner, registry: AgentRegistry, **overrides) -> NexusPlanningRunner:
    values: dict[str, object] = {
        "classifier": MagicMock(),
        "planner": planner,
        "registry": registry,
        "hitl": MagicMock(),
        "publish": AsyncMock(),
        "finish_task": AsyncMock(),
        "maybe_checkpoint": AsyncMock(),
    }
    values.update(overrides)
    return NexusPlanningRunner(**values)


def _outcomes(task: Task) -> list[str]:
    return [entry["outcome"] for entry in json.loads(task.metadata[PLAN_REPAIR_HISTORY_METADATA_KEY])]


def test_valid_plan_is_admitted_unchanged() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=[]))
    task = _task()

    admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(task, None)

    assert admission.errors == []
    assert len(llm.prompts) == 1
    assert PLAN_REPAIR_SUPPORTED_METADATA_KEY not in admission.plan.plan_metadata
    assert PLAN_REPAIR_HISTORY_METADATA_KEY not in admission.plan.plan_metadata
    assert PLAN_REPAIR_HISTORY_METADATA_KEY not in task.metadata


def test_admitted_plan_records_comparison_facts() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=["missing"]), _llm_json(registry, depends_on=[]))

    admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(_task(), None)

    metadata = admission.plan.plan_metadata
    assert metadata["planner_source"] == "engine"
    assert metadata["used_fallback"] == "false"
    assert metadata["proposed_step_count"] == "1"
    assert metadata["accepted_step_count"] == "1"
    assert float(metadata["planning_latency_ms"]) >= 0.0


def test_goal_reaches_the_planner_and_is_not_kept_on_the_task() -> None:
    registry = _registry()
    seen: list[object] = []

    class _GoalPlanner(_DeterministicInvalidPlanner):
        def plan(self, task, registry):
            seen.append(task.metadata.get(PLAN_ACCEPTED_GOAL_METADATA_KEY))
            return super().plan(task, registry)

    task = _task()
    task.metadata[PLAN_ACCEPTED_GOAL_METADATA_KEY] = "from-task-input"

    _runner(_GoalPlanner(), registry)._plan_and_admit(task, None)

    assert seen == [None]
    assert PLAN_ACCEPTED_GOAL_METADATA_KEY not in task.metadata


def test_invalid_plan_is_repaired_with_validator_errors() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=["missing"]), _llm_json(registry, depends_on=[]))
    task = _task()

    admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(task, None)

    assert admission.errors == []
    assert len(llm.prompts) == 2
    assert "unknown depends_on 'missing'" in llm.prompts[1]
    assert _outcomes(task) == ["invalid", "repaired"]
    assert PLAN_REPAIR_REQUEST_METADATA_KEY not in task.metadata


def test_limit_reached_uses_validated_fallback() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=["missing"]))
    task = _task()

    admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(task, None)

    assert admission.errors == []
    assert len(llm.prompts) == 2
    assert admission.plan.plan_metadata["used_fallback"] == "true"
    assert _outcomes(task) == ["invalid", "invalid", "fallback"]


def test_invalid_fallback_stops_with_typed_reason() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=["missing"]))
    task = _task(agent_id="ghost")

    admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(task, None)

    assert admission.errors
    assert admission.stop_kind is ReasoningFailureKind.PLANNER_VALIDATION_FAILED
    assert _outcomes(task) == ["invalid", "invalid", "fallback_invalid"]


def test_deterministic_planner_is_not_retried_and_stops_without_fallback() -> None:
    planner = _DeterministicInvalidPlanner()
    task = _task()

    admission = _runner(planner, _registry())._plan_and_admit(task, None)

    assert planner.calls == 1
    assert admission.errors
    assert admission.stop_kind is ReasoningFailureKind.PLANNER_VALIDATION_FAILED
    assert _outcomes(task) == ["invalid"]


def test_policy_denial_ends_repair() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=["missing"]))
    policy = _PolicySequence(PolicyAction.DENY)
    task = _task()

    admission = _runner(_LlmPlanner(llm), registry, policy_engine=policy)._plan_and_admit(task, _SCOPE)

    assert len(llm.prompts) == 1
    assert policy.calls == 1
    assert admission.stop_kind is ReasoningFailureKind.PLANNER_POLICY_BLOCKED
    assert admission.errors[0] == "pre_model_denied"
    assert _outcomes(task) == ["invalid", "policy_denied"]


def test_exhausted_replan_budget_ends_repair_before_model_call() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=["missing"]))
    task = _task()
    execution_id = mint_execution_id()
    identity_token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=execution_id,
        task_id=task.task_id,
    )
    budget_token = bind_root_execution_budget(
        execution_id=execution_id,
        ledger=create_execution_budget_ledger(RunBudget(max_replans=0)),
    )
    try:
        admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(task, None)
    finally:
        reset_active_execution_budget(budget_token)
        reset_active_execution_identity(identity_token)

    assert len(llm.prompts) == 1
    assert admission.errors == []
    assert _outcomes(task) == ["invalid", "budget_exhausted", "fallback"]


def test_task_supplied_repair_request_does_not_steer_first_call() -> None:
    registry = _registry()
    llm = _ScriptedLLM(_llm_json(registry, depends_on=[]))
    task = _task()
    task.metadata[PLAN_REPAIR_REQUEST_METADATA_KEY] = {"use_fallback": True}

    admission = _runner(_LlmPlanner(llm), registry)._plan_and_admit(task, None)

    assert len(llm.prompts) == 1
    assert admission.plan.plan_metadata["used_fallback"] == "false"


@pytest.mark.asyncio
async def test_run_stops_invalid_plan_as_failed_with_reason() -> None:
    hitl = MagicMock()
    hitl.run_lifecycle_hook = AsyncMock(return_value=None)
    classifier = MagicMock()
    classifier.classify.side_effect = lambda task: task
    finish_task = AsyncMock()
    runner = _runner(
        _DeterministicInvalidPlanner(),
        _registry(),
        classifier=classifier,
        hitl=hitl,
        finish_task=finish_task,
        execution_identity=ActiveExecutionIdentity(),
    )
    task = _task()
    lifecycle = MagicMock()
    token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        task_id=task.task_id,
    )
    try:
        outcome = await runner.run(
            task,
            lifecycle=lifecycle,
            trace_emitter=MagicMock(),
            runtime_event_metric_scope=MagicMock(),
        )
    finally:
        reset_active_execution_identity(token)

    assert outcome.plan is None
    assert task.metadata["reasoning_failure_kind"] == ReasoningFailureKind.PLANNER_VALIDATION_FAILED.value
    validation = finish_task.await_args.kwargs["validation"]
    assert validation.valid is False
    assert validation.errors == ["step 's1': unknown agent_id 'ghost'"]
