# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: a blocked step is never a success and a safe stop is not repeated."""

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_execution_result import AgentExecutionStatus
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.interrupts.handler import GovernanceResolution, is_safe_stop
from intergrax.runtime.nexus.agents.runtime_answer_mapping import runtime_answer_to_agent_result
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.nexus.responses.response_schema import RuntimeAnswer
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task
from intergrax.runtime.task.task_state import ControlledStopReason

pytestmark = pytest.mark.unit


def _result(action: PolicyAction, **policy: object):
    resolution = GovernanceResolution(
        policy_decision=PolicyDecision(action=action, reason="blocked_why", **policy),
        agent_decision=AgentDecision(type=AgentDecisionType.CONTINUE),
    )
    answer = RuntimeAnswer(run_id="run-1", answer="looks fine")
    return runtime_answer_to_agent_result(answer, agent_id="a", valid=True, governance=resolution)


@pytest.mark.parametrize(
    ("action", "policy"),
    [
        (PolicyAction.DENY, {}),
        (
            PolicyAction.ESCALATE,
            {"enforcement_level": EnforcementLevel.MANDATORY, "policy_rule_id": "default.interrupt_budget"},
        ),
    ],
)
def test_blocked_decision_with_a_valid_answer_fails(action: PolicyAction, policy: dict) -> None:
    execution = _result(action, **policy)

    assert execution.status is AgentExecutionStatus.FAILED
    assert "blocked_why" in execution.errors


def test_allowed_decision_completes() -> None:
    assert _result(PolicyAction.ALLOW).status is AgentExecutionStatus.COMPLETED


def test_pause_still_waits() -> None:
    assert _result(PolicyAction.REQUIRE_HUMAN).status is AgentExecutionStatus.NEEDS_INPUT


def test_denied_node_is_a_safe_stop_for_the_run() -> None:
    graph = SimpleNamespace(
        nodes=[
            SimpleNamespace(
                status=graph_runner.ExecutionNodeStatus.FAILED,
                execution_result=_result(PolicyAction.DENY),
            ),
        ],
    )

    reason = graph_runner._failed_run_stop_reason(graph)  # noqa: SLF001

    assert reason is ControlledStopReason.DENIED
    assert is_safe_stop(reason)


async def _attempts(execution) -> int:
    agent = SimpleNamespace(get_contract=lambda: SimpleNamespace(id="a"))
    engine = RetryEngine(AgentRegistry(), policy=RetryPolicy(max_retries=1))
    seen: list[str] = []

    async def execute_fn(_agent):
        seen.append("run")
        return execution

    await engine.execute_with_retry(
        Task(tenant_id="t1", user_id="u1", message="retry"),
        agent,
        execute_fn,
        validate_fn=lambda _execution, _agent: ValidationResult(valid=False, errors=["failed"]),
    )
    return len(seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "policy"),
    [
        (PolicyAction.DENY, {}),
        (
            PolicyAction.ESCALATE,
            {"enforcement_level": EnforcementLevel.MANDATORY, "policy_rule_id": "default.interrupt_budget"},
        ),
    ],
)
async def test_safe_stop_runs_once(action: PolicyAction, policy: dict) -> None:
    assert await _attempts(_result(action, **policy)) == 1


@pytest.mark.asyncio
async def test_ordinary_failure_is_still_retried() -> None:
    assert await _attempts(_result(PolicyAction.ALLOW)) == 2
