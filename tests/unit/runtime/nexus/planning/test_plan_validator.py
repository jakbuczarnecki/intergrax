# © Artur Czarnecki. All rights reserved.

import pytest
from intergrax.runtime.nexus.planning.plan_validator import validate_nexus_plan
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep
from intergrax.runtime.registry.agent_registry import AgentRegistry

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_validate_nexus_plan_rejects_unknown_depends_on() -> None:
    plan = NexusPlan(
        task_id="t1",
        classification="multi_agent",
        steps=[
            PlanStep(step_id="a", agent_id="agent_a"),
            PlanStep(step_id="b", agent_id="agent_b", depends_on=["missing"]),
        ],
    )
    registry = AgentRegistry()

    class _AgentA(EchoAgent):
        def get_contract(self):
            contract = super().get_contract()
            contract.id = "agent_a"
            return contract

    class _AgentB(EchoAgent):
        def get_contract(self):
            contract = super().get_contract()
            contract.id = "agent_b"
            return contract

    registry.register(_AgentA())
    registry.register(_AgentB())
    errors = validate_nexus_plan(plan, registry)
    assert any("unknown depends_on" in err for err in errors)


def _echo_plan(*steps: tuple[str, list[str]]) -> tuple[NexusPlan, AgentRegistry]:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    agent_id = registry.list_agent_ids()[0]
    plan = NexusPlan(
        task_id="t1",
        classification="multi_agent",
        steps=[PlanStep(step_id=step_id, agent_id=agent_id, depends_on=deps) for step_id, deps in steps],
    )
    return plan, registry


@pytest.mark.parametrize(
    ("steps", "code"),
    [
        ([("a", ["b"]), ("b", ["a"])], "[dependency_cycle]"),
        ([("a", ["a"])], "[dependency_cycle]"),
        ([("a", []), ("a", [])], "[duplicate_step]"),
        ([("a", []), ("b", ["a", "a"])], "[duplicate_dependency]"),
        ([(" ", [])], "[missing_step_id]"),
    ],
)
def test_validate_nexus_plan_rejects_invalid_graph(steps, code) -> None:
    plan, registry = _echo_plan(*steps)
    errors = validate_nexus_plan(plan, registry)
    assert len(errors) == 1
    assert errors[0].endswith(code)


def test_validate_nexus_plan_names_steps_blocked_by_a_cycle() -> None:
    plan, registry = _echo_plan(("root", []), ("a", ["root", "b"]), ("b", ["a"]), ("after", ["b"]))
    errors = validate_nexus_plan(plan, registry)
    assert errors == [
        "steps ['a', 'after', 'b']: form or depend on a dependency cycle and can never run [dependency_cycle]",
    ]


def test_validate_nexus_plan_accepts_diamond_graph() -> None:
    plan, registry = _echo_plan(("a", []), ("b", ["a"]), ("c", ["a"]), ("d", ["b", "c"]))
    assert validate_nexus_plan(plan, registry) == []


def test_validate_nexus_plan_rejects_unknown_agent_id() -> None:
    plan = NexusPlan(
        task_id="t1",
        classification="single_agent",
        steps=[PlanStep(step_id="a", agent_id="ghost")],
    )
    registry = AgentRegistry()
    errors = validate_nexus_plan(plan, registry)
    assert any("unknown agent_id" in err for err in errors)
