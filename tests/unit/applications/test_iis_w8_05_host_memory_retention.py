# © Artur Czarnecki. All rights reserved.

"""IIS-W8-05: the host's declared retention reaches the agent's memory view as an upper limit."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from intergrax.agents.harness_reference_agent import HarnessReferenceAgent
from intergrax.applications._shared.host_orchestration_backend_spec_builder import (
    build_host_orchestration_loop_init_spec_from_environment,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType
from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task_memory import InMemoryTaskMemoryStore, TaskMemoryCoordinator
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_runtime_request_for_tests,
    canonical_execution_identity_scope,
)
from testing_support.nexus_loop_from_environment import build_nexus_loop_from_environment

pytestmark = pytest.mark.unit

_NAMESPACE = "stm:notes"
_KEPT = str({"note": "kept"})


class _ReadingAgent(HarnessReferenceAgent):
    def get_contract(self) -> AgentContract:
        return AgentContract(
            id="reading-agent",
            name="Reading Agent",
            description="reads one short-term record",
            capabilities=["memory.demo"],
            max_steps=2,
        )

    def build_context(self, request: RuntimeRequest) -> RuntimeContext:
        config = RuntimeConfig(
            llm_adapter=FakeLLMAdapter(fixed_text="ok"),
            enable_rag=False,
            production_mode=False,
            tenant_id=request.tenant_id,
            enable_user_longterm_memory=False,
        )
        return RuntimeContext.build(config=config, session_manager=build_in_memory_session_manager())

    def get_steps(self, context: RuntimeExecutionContext) -> list[AgentStep]:
        return [AgentStep(step_id="read", step_name="read", step_index=0)]

    async def run_step(self, step: AgentStep, ctx: RuntimeExecutionContext) -> StepOutput:
        assert ctx.memory_view is not None
        return StepOutput(step_id=step.step_id, summary=str(await ctx.memory_view.read(_NAMESPACE, "k")))

    def decide_after_step(
        self, step: AgentStep, output: StepOutput | None, ctx: RuntimeExecutionContext
    ) -> AgentDecision:
        return AgentDecision(type=AgentDecisionType.COMPLETE, reason="done")


def _environment(retention_days: int | None) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="w8-05.retention")
    env.memory_profile.retention_days = retention_days
    return env


async def _agent_reads(*, host_days: int | None, metadata: dict[str, object], age_days: int) -> str:
    """What the agent reads through a loop composed from the host environment."""
    store = InMemoryTaskMemoryStore()
    loop = build_nexus_loop_from_environment(AgentRegistry(), env=_environment(host_days), task_memory_store=store)
    request = build_runtime_request_for_tests(
        seed="iis-w8-05-retention",
        tenant_id="t1",
        agent_id="reading-agent",
        user_id="u1",
        session_id="s1",
        message="read",
    )
    request = replace(
        request,
        metadata=dict(metadata),
        canonical_identity=RequestIdentity(
            tenant_id="t1", user_id="u1", principal_type=PrincipalType.USER, auth_subject="u1"
        ),
    )
    record = TaskMemoryCoordinator.write(
        store,
        tenant_id="t1",
        task_id=str(request.task_id),
        namespace=_NAMESPACE,
        key="k",
        value={"note": "kept"},
    )
    stamp = (datetime.now(UTC) - timedelta(days=age_days)).isoformat()
    store.put(record.model_copy(update={"updated_at_utc": stamp}))
    executor = loop._engine.uaep_executor  # noqa: SLF001 - the executor the composition built
    with canonical_execution_identity_scope(str(request.run_id)):
        answer, _, _ = await executor.execute(_ReadingAgent(), request)
    return answer.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("host_days", "metadata", "age_days", "readable"),
    [
        (30, {}, 31, False),
        (30, {}, 10, True),
        (30, {"memory_retention_days": 365}, 31, False),
        (30, {"memory_retention_days": 7}, 10, False),
        (30, {"memory_retention_days": "never"}, 31, False),
        (30, {"memory_retention_days": 0}, 31, False),
        (30, {"memory_retention_days": float("inf")}, 31, False),
        (30, {"memory_retention_days": None}, 31, False),
        (None, {}, 3650, True),
        (None, {"memory_retention_days": 7}, 10, False),
    ],
    ids=[
        "host-limit-applies",
        "within-host-limit",
        "request-cannot-extend",
        "request-may-shorten",
        "invalid-text",
        "invalid-zero",
        "invalid-infinity",
        "request-cannot-remove",
        "undeclared-keeps-everything",
        "undeclared-request-limit",
    ],
)
async def test_host_retention_is_the_ceiling_of_what_an_agent_reads(
    host_days: int | None, metadata: dict[str, object], age_days: int, readable: bool
) -> None:
    answer = await _agent_reads(host_days=host_days, metadata=metadata, age_days=age_days)

    assert answer == (_KEPT if readable else "None")


@pytest.mark.parametrize(
    ("profile_days", "config_days", "expected"),
    [(30, 10, 10), (10, 30, 10), (None, 30, 30), (30, None, 30), (None, None, None)],
)
def test_spec_takes_the_shortest_declared_retention(
    profile_days: int | None, config_days: int | None, expected: int | None
) -> None:
    config = RuntimeConfig(llm_adapter=FakeLLMAdapter(fixed_text="ok"), enable_rag=False)
    config.memory_retention_days = config_days

    spec = build_host_orchestration_loop_init_spec_from_environment(
        AgentRegistry(), env=_environment(profile_days), runtime_config=config
    )

    assert spec.memory_retention_days == expected
