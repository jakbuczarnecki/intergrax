# © Artur Czarnecki. All rights reserved.

"""Planner context and proposal records of the LLM plan builder (IIS-W3-01)."""

from __future__ import annotations

import json

import pytest
from intergrax.contracts.execution_identity import mint_execution_id
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.execution.active_execution_budget import (
    bind_root_execution_budget,
    reset_active_execution_budget,
)
from intergrax.runtime.execution.budget.ledger import create_execution_budget_ledger
from intergrax.runtime.nexus.planning.nexus_llm_plan_builder import build_nexus_plan_from_llm
from intergrax.runtime.nexus.planning.task_planner import TaskPlanner
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import FakeLLMAdapter

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _RecordingLLM(FakeLLMAdapter):
    def __init__(self, text: str) -> None:
        super().__init__(fixed_text=text)
        self.prompts: list[str] = []

    def generate_messages(self, messages, *, temperature=None, max_tokens=None, run_id=None):
        self.prompts.append(messages[-1].content)
        return super().generate_messages(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            run_id=run_id,
        )


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    return registry


def _task() -> Task:
    return Task(
        tenant_id="t",
        user_id="u",
        message="hi",
        context=TaskContext(intent="greet"),
        metadata={"constraints": {"region": "eu"}},
    )


def test_prompt_carries_agents_constraints_limits_and_step_ids() -> None:
    registry = _registry()
    agent_id = registry.list_agent_ids()[0]
    contract = registry.get_contract(agent_id)
    llm = _RecordingLLM("not json")
    token = bind_root_execution_budget(
        execution_id=mint_execution_id(),
        ledger=create_execution_budget_ledger(RunBudget(max_tool_calls=3)),
    )
    try:
        build_nexus_plan_from_llm(_task(), registry, llm, fallback=TaskPlanner())
    finally:
        reset_active_execution_budget(token)

    prompt = llm.prompts[0]
    assert "Intent: 'greet'" in prompt
    assert '"region": "eu"' in prompt
    assert f"- {agent_id}: capabilities={sorted(contract.capabilities)}" in prompt
    assert "tool_calls=3" in prompt
    assert "llm_calls=" not in prompt
    assert "llm_step_1" in prompt


@pytest.mark.parametrize("agent_id", [None, "ghost"])
def test_plan_records_the_proposal(agent_id: str | None) -> None:
    registry = _registry()
    proposed = agent_id or registry.list_agent_ids()[0]
    llm = _RecordingLLM(json.dumps({"steps": [{"agent_id": proposed, "depends_on": []}]}))

    plan = build_nexus_plan_from_llm(_task(), registry, llm, fallback=TaskPlanner())

    assert json.loads(plan.plan_metadata["proposed_steps"]) == [{"agent_id": proposed, "depends_on": []}]
    assert plan.plan_metadata["used_fallback"] == str(agent_id is not None).lower()
