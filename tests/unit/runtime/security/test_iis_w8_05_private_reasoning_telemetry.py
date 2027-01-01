# © Artur Czarnecki. All rights reserved.

"""IIS-W8-05 N1: private reasoning of a plan revision request reaches no runtime event."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_decision import AgentDecision, AgentDecisionType, PlanDelta
from intergrax.contracts.agent_step import AgentStep, StepOutput
from intergrax.contracts.runtime_execution_context import RuntimeExecutionContext
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.events.runtime_event import RuntimeEventType
from intergrax.runtime.nexus.uaep import UAEPExecutor
from testing_support.builder import build_runtime_request_for_tests, canonical_governed_execution_scope
from tests.unit.agents.test_uaep_executor import _UaepStubAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_PRIVATE = "my private chain of thought"


class _RevisingAgent(_UaepStubAgent):
    def get_contract(self) -> AgentContract:
        return super().get_contract().model_copy(update={"id": "uaep-reviser"})

    def decide_after_step(
        self, step: AgentStep, output: StepOutput | None, ctx: RuntimeExecutionContext
    ) -> AgentDecision:
        return AgentDecision(
            type=AgentDecisionType.MODIFY_PLAN,
            reason=_PRIVATE,
            payload={"scratchpad": _PRIVATE},
            suggested_plan_delta=PlanDelta(
                description=_PRIVATE, add_nodes=[{"step_id": "b"}], parent_plan_id="p", parent_revision=0
            ),
        )


@pytest.mark.asyncio
async def test_private_reasoning_is_in_no_event_of_a_real_uaep_run() -> None:
    bus = RuntimeEventBus()
    seed = "iis-w8-05-private-reasoning"
    request = build_runtime_request_for_tests(
        seed=seed, tenant_id="t1", user_id="u1", session_id="s1", agent_id="uaep-reviser", message="hi"
    )

    with canonical_governed_execution_scope(seed):
        answer, _validation, _governance = await UAEPExecutor(event_bus=bus).execute(_RevisingAgent(), request)

    events = list(bus.history)
    assert RuntimeEventType.DECISION_EMITTED in {event.event_type for event in events}
    assert not [event.event_type for event in events if _PRIVATE in event.model_dump_json()]
    assert _PRIVATE not in str(answer)
