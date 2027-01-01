# © Artur Czarnecki. All rights reserved.

"""IIS-W5-04 P1: what one agent receives carries no other branch's sensitive data."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.context.shared_task_context import load_shared_task_context
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.nexus.planning.task_planner import PlanStep
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit

_NEEDED = "invoice 17 is open"
_SENSITIVE = "salary of J. Doe is 12345"


def _node(node_id: str, *depends_on: str) -> ExecutionNode:
    return ExecutionNode(node_id=node_id, agent_id="reader", depends_on=list(depends_on))


def _result(text: str) -> AgentExecutionResult:
    return AgentExecutionResult(
        agent_id="writer",
        run_id="r",
        status=AgentExecutionStatus.COMPLETED,
        summary=text,
        structured_data={"answer": text},
    )


def test_agent_copy_holds_required_evidence_and_not_the_other_branch() -> None:
    manager = ContextManager()
    task = Task(tenant_id="t1", user_id="u1", message="reconcile", context=TaskContext())
    manager.record_node_output(task, _node("ledger"), _result(_NEEDED))
    manager.record_node_output(task, _node("payroll"), _result(_SENSITIVE))

    bundle = manager.build_agent_context(
        task,
        _node("report", "ledger"),
        {"ledger": _result(_NEEDED), "payroll": _result(_SENSITIVE)},
        plan_step=PlanStep(step_id="report", description="report open invoices"),
    )
    agent_task = manager.apply_to_task(task, bundle)

    received = agent_task.message + str(agent_task.metadata)
    assert _NEEDED in received
    assert _SENSITIVE not in received
    # The task itself keeps the record; only the agent copy is cut.
    stored = load_shared_task_context(task)
    assert stored is not None
    assert "payroll" in stored.structured_outputs
