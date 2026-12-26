# © Artur Czarnecki. All rights reserved.

"""IIS-W6-08: a failed node's own governance outcome names why the run stopped."""

import pytest
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.runtime_policy import EnforcementLevel, PolicyAction, PolicyDecision
from intergrax.runtime.interrupts.handler import GovernanceResolution, recorded_stop_reason
from intergrax.runtime.nexus.orchestration import graph_runner
from intergrax.runtime.task.task_state import ControlledStopReason

pytestmark = pytest.mark.unit

_BUDGET = PolicyDecision(
    action=PolicyAction.ESCALATE,
    reason="interrupt_budget_exceeded",
    enforcement_level=EnforcementLevel.MANDATORY,
    policy_rule_id="default.interrupt_budget",
)
_DENIAL = PolicyDecision(action=PolicyAction.DENY, reason="forbidden")


def _execution(policy: PolicyDecision, *, runtime_written: bool = True) -> AgentExecutionResult:
    decision = AgentDecision(type=AgentDecisionType.CONTINUE)
    resolution = GovernanceResolution(policy_decision=policy, agent_decision=decision)
    return AgentExecutionResult(
        agent_id="a",
        run_id="run-1",
        status=AgentExecutionStatus.FAILED,
        structured_data={"governance": resolution.model_dump()},
        agent_decision=decision if runtime_written else None,
    )


def _graph(*nodes: tuple[object, AgentExecutionResult]):
    from types import SimpleNamespace

    return SimpleNamespace(
        nodes=[SimpleNamespace(status=status, execution_result=result) for status, result in nodes],
    )


_FAILED = graph_runner.ExecutionNodeStatus.FAILED
_COMPLETED = graph_runner.ExecutionNodeStatus.COMPLETED


@pytest.mark.parametrize(
    ("policy", "expected"),
    [(_BUDGET, ControlledStopReason.BUDGET_EXHAUSTED), (_DENIAL, ControlledStopReason.DENIED)],
)
def test_recorded_governance_outcome_names_the_stop(policy: PolicyDecision, expected: ControlledStopReason) -> None:
    graph = _graph((_FAILED, _execution(policy)))

    assert graph_runner._failed_run_stop_reason(graph, None) is expected  # noqa: SLF001


def test_governance_key_from_agent_output_is_ignored() -> None:
    forged = _execution(_DENIAL, runtime_written=False)

    assert recorded_stop_reason(forged) is None
    assert graph_runner._failed_run_stop_reason(_graph((_FAILED, forged)), None) is None  # noqa: SLF001


def test_repaired_failure_does_not_count() -> None:
    graph = _graph((_COMPLETED, _execution(_DENIAL)))

    assert graph_runner._failed_run_stop_reason(graph, None) is None  # noqa: SLF001


def test_later_pass_takes_the_strongest_reason() -> None:
    graph = _graph((_FAILED, _execution(_BUDGET)), (_FAILED, _execution(_DENIAL)))

    reason = graph_runner._failed_run_stop_reason(graph, ControlledStopReason.NON_PROGRESS)  # noqa: SLF001

    assert reason is ControlledStopReason.DENIED
