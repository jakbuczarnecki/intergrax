# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: a blocked step is never a success and a safe stop is not repeated."""

from types import SimpleNamespace

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_execution_result import AgentExecutionStatus
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.runtime.interrupts.handler import GovernanceResolution
from intergrax.runtime.nexus.agents.runtime_answer_mapping import runtime_answer_to_agent_result
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.nexus.responses.response_schema import RuntimeAnswer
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
    assert reason in graph_runner._SAFE_STOP_REASONS  # noqa: SLF001
