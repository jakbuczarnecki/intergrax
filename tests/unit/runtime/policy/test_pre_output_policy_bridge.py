# © Artur Czarnecki. All rights reserved.

"""Pre-output answer mapping: a human pause is not a policy block."""

import pytest
from intergrax.contracts.runtime_policy import PolicyAction, PolicyDecision
from intergrax.runtime.policy.policy_engine import PolicyEngine
from intergrax.runtime.policy.pre_output_policy_bridge import apply_pre_output_policy
from intergrax.runtime.task.task import Task, TaskState

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _DenyingPolicyEngine(PolicyEngine):
    def evaluate_pre_output(self, *, tenant_id: str, agent_id: str, output_chars: int) -> PolicyDecision:
        return PolicyDecision(
            action=PolicyAction.DENY,
            reason="tenant_output_denied",
            policy_rule_id="test.pre_output_deny",
        )


def _task(state: TaskState) -> Task:
    task = Task(tenant_id="t1", user_id="u1", message="Acme Corp Q1")
    task.state = state
    return task


def test_paused_for_human_without_output_is_not_policy_blocked():
    answer, decision = apply_pre_output_policy(PolicyEngine(), _task(TaskState.WAITING_FOR_HUMAN), answer="")

    assert answer == ""
    assert decision.action is PolicyAction.DENY


@pytest.mark.parametrize("state", [TaskState.COMPLETED, TaskState.FAILED])
def test_empty_terminal_output_stays_policy_blocked(state):
    answer, _ = apply_pre_output_policy(PolicyEngine(), _task(state), answer="")

    assert answer.startswith("[POLICY_BLOCKED]")


@pytest.mark.parametrize("output", ["", "partial draft"])
def test_policy_deny_while_paused_stays_policy_blocked(output):
    answer, _ = apply_pre_output_policy(_DenyingPolicyEngine(), _task(TaskState.WAITING_FOR_HUMAN), answer=output)

    assert answer.startswith("[POLICY_BLOCKED]")
