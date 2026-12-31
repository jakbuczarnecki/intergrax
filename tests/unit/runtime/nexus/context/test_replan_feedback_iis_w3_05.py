# © Artur Czarnecki. All rights reserved.

"""IIS-W3-05: feedback on a replaced strategy reaches the affected agents and nobody else."""

from __future__ import annotations

import pytest
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution.execution_graph import ExecutionNode
from intergrax.runtime.task.task import Task

pytestmark = [pytest.mark.unit]

_REASON = "non_progress:repeated_plan; repeated=plan:abc"


@pytest.mark.asyncio
async def test_replan_feedback_is_part_of_the_affected_agent_context_only() -> None:
    task = Task(tenant_id="t1", user_id="u1", message="fix the report")
    affected = ExecutionNode(node_id="a", agent_id="echo", metadata={"replan_feedback": [_REASON]})
    other = ExecutionNode(node_id="b", agent_id="echo")
    context = ContextManager()

    seen = {}
    for node in (affected, other):
        bundle = await context.build_agent_context_async(task, node, {})
        seen[node.node_id] = context.apply_to_task(task, bundle).message

    assert _REASON in seen["a"]
    assert _REASON not in seen["b"]
