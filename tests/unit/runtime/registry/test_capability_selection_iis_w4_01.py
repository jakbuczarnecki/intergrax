# © Artur Czarnecki. All rights reserved.

"""IIS-W4-01 — capability-based selection: eligibility, admission and fail-closed refusal."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    reset_active_execution_identity,
)
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.contracts.task_routing import TaskRoutingViolationError
from intergrax.runtime.events.payloads import AgentSelectionPayloadV1, DecisionPayloadV1
from intergrax.runtime.events.payloads.canonical import AGENT_SELECTION_MAX_CANDIDATES
from intergrax.runtime.events.runtime_event import RuntimeEvent, RuntimeEventType
from intergrax.runtime.nexus.agent_router import AgentRouter, AgentRoutingError
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.registry.capability_routing import select_best_capability_match
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit

_RESEARCH = "research.web_search"
_SUMMARY = "research.summarize"


class _Agent:
    def __init__(
        self,
        agent_id: str,
        capability: str,
        *,
        score: float = 1.0,
        matched: bool = True,
        state: AgentLifecycleState = AgentLifecycleState.PRODUCTION,
    ) -> None:
        self._contract = AgentContract(
            id=agent_id,
            name=agent_id,
            description=agent_id,
            capabilities=[capability],
            lifecycle_state=state,
        )
        self._match = CapabilityMatchResult(matched=matched, score=score, rationale="stub")

    def get_contract(self) -> AgentContract:
        return self._contract

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        raise NotImplementedError("selection only")

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return self._match


def _registry(*agents: _Agent) -> AgentRegistry:
    registry = AgentRegistry()
    for agent in agents:
        registry.register(agent)
    return registry


def _task(capability: str | None = None, **updates: object) -> Task:
    return Task(
        tenant_id="t1",
        user_id="u1",
        message="select",
        context=TaskContext(capability=capability),
        **updates,
    )


def test_decisions_record_chosen_and_rejected_with_separate_admission() -> None:
    registry = _registry(
        _Agent("best", _RESEARCH, score=2.0),
        _Agent("declines", _RESEARCH, matched=False),
        _Agent("retired", _RESEARCH, score=9.0, state=AgentLifecycleState.RETIRED),
        _Agent("other", _SUMMARY),
    )

    route = select_best_capability_match(registry, _task(_RESEARCH), _RESEARCH)

    assert route.selected is not None
    assert route.selected.get_contract().id == "best"
    decisions = {
        match.agent_id: (match.matched, admission.routable)
        for match, admission in route.candidate_decisions
        if admission is not None
    }
    assert decisions == {
        "best": (True, True),
        "declines": (False, True),
        "retired": (False, False),
    }


def test_selection_is_independent_of_registration_order() -> None:
    for order in (("a", "b"), ("b", "a")):
        registry = _registry(*(_Agent(agent_id, _RESEARCH) for agent_id in order))
        router = AgentRouter(registry, production_mode=False)

        assert router.route(_task(_RESEARCH)).get_contract().id == "a"


@pytest.mark.parametrize(
    ("agents", "reason_code"),
    [
        ((), "no_capability_match"),
        ((_Agent("declines", _RESEARCH, matched=False),), "no_qualified_candidate"),
        (
            (_Agent("retired", _RESEARCH, state=AgentLifecycleState.RETIRED),),
            "no_admitted_candidate",
        ),
    ],
)
def test_capability_without_qualified_agent_fails_closed(
    agents: tuple[_Agent, ...],
    reason_code: str,
) -> None:
    # An agent that accepts any task but does not declare the capability is no substitute.
    router = AgentRouter(
        _registry(*agents, _Agent("generalist", _SUMMARY)),
        production_mode=True,
    )

    with pytest.raises(AgentRoutingError) as caught:
        router.route(_task(_RESEARCH))

    assert caught.value.reason_code == reason_code


def test_unregistered_requested_agent_is_not_replaced() -> None:
    router = AgentRouter(_registry(_Agent("a", _RESEARCH)), production_mode=False)

    with pytest.raises(AgentRoutingError) as caught:
        router.route(_task(_RESEARCH, agent_id="ghost"))

    assert caught.value.reason_code == "requested_agent_not_registered"


@pytest.mark.parametrize(
    "task",
    [
        _task(agent_id="pkg.module.EvilAgent"),
        _task("pkg.module.EvilAgent"),
    ],
)
def test_import_path_is_refused(task: Task) -> None:
    router = AgentRouter(_registry(_Agent("a", _RESEARCH)), production_mode=False)

    with pytest.raises(TaskRoutingViolationError):
        router.route(task)


def test_roles_jointly_cover_requested_capabilities() -> None:
    router = AgentRouter(
        _registry(_Agent("researcher", _RESEARCH), _Agent("summarizer", _SUMMARY)),
        production_mode=False,
    )

    roles = router.route_roles(_task(), [_SUMMARY, _RESEARCH])

    assert {selection.capability: selection.selected_agent_id for _, selection in roles} == {
        _RESEARCH: "researcher",
        _SUMMARY: "summarizer",
    }


def test_uncovered_role_returns_no_partial_team() -> None:
    router = AgentRouter(_registry(_Agent("researcher", _RESEARCH)), production_mode=False)

    with pytest.raises(AgentRoutingError) as caught:
        router.route_roles(_task(), [_RESEARCH, _SUMMARY])

    assert caught.value.capability == _SUMMARY


class _RecordingBus:
    def __init__(self) -> None:
        self.events: list[RuntimeEvent] = []

    def record(self, event: RuntimeEvent, *, tenant_id: str | None = None) -> None:
        self.events.append(event)


def _route_recorded(router: AgentRouter, task: Task) -> None:
    token = bind_active_execution_identity(
        run_id=mint_run_id(),
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
    )
    try:
        router.route(task)
    finally:
        reset_active_execution_identity(token)


def test_selection_event_carries_bounded_candidate_decisions() -> None:
    bus = _RecordingBus()
    agents = [_Agent(f"a{index:02d}", _RESEARCH) for index in range(AGENT_SELECTION_MAX_CANDIDATES + 2)]
    agents.append(_Agent("z_best", _RESEARCH, score=2.0))

    _route_recorded(AgentRouter(_registry(*agents), production_mode=False, event_bus=bus), _task(_RESEARCH))

    typed = AgentSelectionPayloadV1.from_envelope(bus.events[0].payload)
    assert typed.candidate_count == len(agents)
    assert len(typed.candidate_decisions) == AGENT_SELECTION_MAX_CANDIDATES
    assert typed.candidate_decisions[0].agent_id == "z_best"


def test_refusal_leaves_a_decision_record() -> None:
    bus = _RecordingBus()
    router = AgentRouter(
        _registry(_Agent("declines", _RESEARCH, matched=False)),
        production_mode=True,
        event_bus=bus,
    )

    with pytest.raises(AgentRoutingError):
        _route_recorded(router, _task(_RESEARCH))

    [event] = bus.events
    assert event.event_type == RuntimeEventType.DECISION_EMITTED
    assert event.payload["candidate_decisions"][0]["agent_id"] == "declines"
    assert DecisionPayloadV1.from_envelope(event.payload).reason == "no_qualified_candidate"


def test_selection_payload_without_candidate_decisions_still_decodes() -> None:
    typed = AgentSelectionPayloadV1.from_envelope(
        {
            "payload_schema_id": "agent_selection.v1",
            "payload_schema_version": 1,
            "data": {"selected_agent_id": "a"},
        },
    )

    assert typed.candidate_decisions == ()
    assert typed.candidate_count == 0
