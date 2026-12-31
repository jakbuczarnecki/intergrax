# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.contracts.resilience_policy import (
    FailureClass,
    FailureResponse,
    ResiliencePolicy,
)
from intergrax.contracts.validation import ValidationResult
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.resilience.policy_resolver import resolve_failure_action
from intergrax.runtime.task.task import Task

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_quality_failure_retries_with_alternate_agent() -> None:
    """The policy asks for another agent; the graph hands the role over, so the engine does not repeat."""
    policy = ResiliencePolicy(max_attempts=3)
    resolution = resolve_failure_action(FailureClass.QUALITY_ERROR, policy=policy, attempt=0)
    assert resolution.response is FailureResponse.RETRY_ALTERNATE

    task = Task(tenant_id="t1", user_id="u1", message="m")
    task.metadata["resilience_policy.v1"] = policy.model_dump(mode="json")
    engine = RetryEngine(AgentRegistry())
    decision = engine.decide(
        task,
        agent_id="failed_agent",
        validation=ValidationResult(valid=False, errors=["quality"]),
        attempt=0,
    )
    assert decision.should_retry is False
    assert engine.allows_exchange is True


def test_max_attempts_escalates() -> None:
    resolution = resolve_failure_action(
        FailureClass.QUALITY_ERROR,
        policy=ResiliencePolicy(max_attempts=1),
        attempt=1,
    )
    assert resolution.response is FailureResponse.ESCALATE
