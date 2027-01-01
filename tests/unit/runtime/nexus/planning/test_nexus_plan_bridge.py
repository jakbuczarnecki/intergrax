# © Artur Czarnecki. All rights reserved.

import json

import pytest
from intergrax.contracts.reasoning_failure import ReasoningFailureKind
from intergrax.llm_adapters.contracts.provider_error import (
    LLMProviderPermissionError,
    LLMProviderQuotaExhaustedError,
    LLMProviderTimeoutError,
    LLMProviderUnknownError,
)
from intergrax.runtime.nexus.planning.nexus_plan_bridge import (
    build_nexus_plan_unified,
    build_planner_build_debug,
)
from intergrax.runtime.nexus.planning.task_planner import TaskPlanner
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import FakeLLMAdapter

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_build_planner_build_debug_includes_source() -> None:
    payload = build_planner_build_debug(planner_source="engine", used_fallback=True)
    assert payload["planner_source"] == "engine"
    assert payload["used_fallback"] == "true"


@pytest.mark.asyncio
async def test_build_nexus_plan_unified_parses_llm_json() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    agent_id = registry.list_agent_ids()[0]
    llm = FakeLLMAdapter(
        fixed_text=json.dumps({"steps": [{"agent_id": agent_id, "description": "step", "depends_on": []}]})
    )
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    plan, debug = build_nexus_plan_unified(
        task,
        registry,
        llm,
        fallback=TaskPlanner(),
        prompt_text="plan",
        planner_source="engine",
    )
    assert len(plan.steps) == 1
    assert debug.used_fallback is False
    assert plan.plan_metadata.get("planner_source") == "engine"


def test_build_nexus_plan_unified_fallback_on_bad_json() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    llm = FakeLLMAdapter(fixed_text="not json")
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    _plan, debug = build_nexus_plan_unified(
        task,
        registry,
        llm,
        fallback=TaskPlanner(),
        prompt_text="plan",
    )
    assert debug.failure_kind is ReasoningFailureKind.PLANNER_PARSE_FAILED


def test_build_nexus_plan_unified_parse_retries_recover() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    agent_id = registry.list_agent_ids()[0]
    good = json.dumps({"steps": [{"agent_id": agent_id, "description": "step", "depends_on": []}]})

    class RetryLLM(FakeLLMAdapter):
        def __init__(self) -> None:
            super().__init__(fixed_text="bad")
            self._calls = 0

        def generate_messages(self, messages, *, temperature=None, max_tokens=None, run_id=None):
            self._calls += 1
            if self._calls == 1:
                return super().generate_messages(
                    messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id
                )
            self._fixed_text = good
            return super().generate_messages(messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id)

    llm = RetryLLM()
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    plan, debug = build_nexus_plan_unified(
        task,
        registry,
        llm,
        fallback=TaskPlanner(),
        prompt_text="plan",
        planner_parse_retries=1,
    )
    assert len(plan.steps) == 1
    assert debug.used_fallback is False
    assert llm._calls == 2


def test_planner_declares_assumptions_only_about_its_own_steps() -> None:
    registry = AgentRegistry()
    registry.register(EchoAgent())
    agent_id = registry.list_agent_ids()[0]
    valid = {"id": "paged", "statement": "the API is paged", "step_ids": ["llm_step_1"], "check_step_id": "llm_step_1"}
    llm = FakeLLMAdapter(
        fixed_text=json.dumps(
            {
                "steps": [{"agent_id": agent_id, "description": "step", "depends_on": []}],
                "assumptions": [valid, {**valid, "id": "other", "check_step_id": "llm_step_9"}, "text"],
            }
        )
    )
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())

    plan, debug = build_nexus_plan_unified(task, registry, llm, fallback=TaskPlanner(), prompt_text="plan")

    assert debug.used_fallback is False
    assert list(json.loads(plan.plan_metadata["design_assumptions.v1"])) == ["paged"]


class _FaultyLLM(FakeLLMAdapter):
    """Raises ``fault`` for the first ``failures`` calls, then answers."""

    def __init__(self, fault: Exception, *, failures: int, answer: str = "not json") -> None:
        super().__init__(fixed_text=answer)
        self._fault = fault
        self._failures = failures
        self.calls = 0

    def generate_messages(self, messages, *, temperature=None, max_tokens=None, run_id=None):
        self.calls += 1
        if self.calls <= self._failures:
            raise self._fault
        return super().generate_messages(messages, temperature=temperature, max_tokens=max_tokens, run_id=run_id)


def _build_with(llm: FakeLLMAdapter, *, retries: int):
    registry = AgentRegistry()
    registry.register(EchoAgent())
    task = Task(tenant_id="t", user_id="u", message="hi", context=TaskContext())
    return build_nexus_plan_unified(
        task, registry, llm, fallback=TaskPlanner(), prompt_text="plan", planner_parse_retries=retries
    )


def test_transient_provider_fault_is_retried_within_the_attempt_count() -> None:
    answer = json.dumps({"steps": [{"description": "step"}]})
    llm = _FaultyLLM(LLMProviderTimeoutError(provider="p", model="m", retriable=True), failures=1, answer=answer)

    _plan, debug = _build_with(llm, retries=1)

    assert llm.calls == 2
    assert debug.used_fallback is False


def test_persistent_transient_provider_fault_uses_the_typed_fallback() -> None:
    llm = _FaultyLLM(LLMProviderTimeoutError(provider="p", model="m", retriable=True), failures=9)

    plan, debug = _build_with(llm, retries=1)

    assert llm.calls == 2
    assert plan.steps
    assert debug.used_fallback is True
    assert debug.failure_kind is ReasoningFailureKind.PLANNER_PROVIDER_UNAVAILABLE


@pytest.mark.parametrize(
    "fault",
    [
        LLMProviderPermissionError(provider="p", model="m"),
        LLMProviderTimeoutError(provider="p", model="m", retriable=False),
        LLMProviderQuotaExhaustedError(provider="p", model="m", retriable=True),
        LLMProviderUnknownError(provider="p", model="m", retriable=True),
        RuntimeError("budget"),
    ],
)
def test_other_faults_still_propagate(fault: Exception) -> None:
    llm = _FaultyLLM(fault, failures=9)

    with pytest.raises(type(fault)) as raised:
        _build_with(llm, retries=2)

    assert raised.value is fault
    assert llm.calls == 1
