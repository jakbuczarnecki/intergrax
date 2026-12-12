# © Artur Czarnecki. All rights reserved.

"""ECS-X-POSTURE-HANDOFF: handoff target selection follows the router posture."""

from __future__ import annotations

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_handoff import AgentHandoff
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.handoff.coordinator import HandoffCoordinator, HandoffValidationError
from intergrax.runtime.registry.agent_registry import AgentRegistry

pytestmark = pytest.mark.unit

CAP = "ecsx.handoff"
REFUSED = "ecsx_h_dev"
ROUTABLE = "ecsx_h_prod"


class _Agent:
    def __init__(self, agent_id: str, state: AgentLifecycleState) -> None:
        self._contract = AgentContract(
            id=agent_id,
            name=agent_id,
            description="ecsx",
            capabilities=[CAP],
            max_steps=1,
            lifecycle_state=state,
        )

    def get_contract(self) -> AgentContract:
        return self._contract

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        return AgentRunResult(output="ran")

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return CapabilityMatchResult(matched=True, score=1.0, reason="ecsx")


def _registry(*, with_routable: bool = True) -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(_Agent(REFUSED, AgentLifecycleState.DEVELOPMENT))
    if with_routable:
        registry.register(_Agent(ROUTABLE, AgentLifecycleState.PRODUCTION))
    return registry


def _cap_handoff() -> AgentHandoff:
    return AgentHandoff(from_agent_id="src", to_capability=CAP, reason="x")


def _id_handoff(target: str) -> AgentHandoff:
    return AgentHandoff(from_agent_id="src", to_agent_id=target, reason="x")


def test_default_is_lab_and_property_read_only() -> None:
    coordinator = HandoffCoordinator(_registry())
    assert coordinator.production_mode is False
    with pytest.raises(AttributeError):
        coordinator.production_mode = True  # type: ignore[misc]


def test_production_capability_prefers_routable_agent() -> None:
    coordinator = HandoffCoordinator(_registry(), production_mode=True)
    result = coordinator.validate(_cap_handoff(), from_agent_id="src")
    assert result.valid is True
    assert result.resolved_agent_id == ROUTABLE


def test_production_capability_only_non_routable_fails_validation() -> None:
    coordinator = HandoffCoordinator(_registry(with_routable=False), production_mode=True)
    result = coordinator.validate(_cap_handoff(), from_agent_id="src")
    assert result.valid is False
    assert result.resolved_agent_id is None


def test_production_explicit_non_routable_target_rejected() -> None:
    coordinator = HandoffCoordinator(_registry(), production_mode=True)
    with pytest.raises(HandoffValidationError, match="not routable"):
        coordinator.resolve_target_agent_id(_id_handoff(REFUSED))
    result = coordinator.validate(_id_handoff(REFUSED), from_agent_id="src")
    assert result.valid is False


def test_production_explicit_routable_target_accepted() -> None:
    coordinator = HandoffCoordinator(_registry(), production_mode=True)
    assert coordinator.resolve_target_agent_id(_id_handoff(ROUTABLE)) == ROUTABLE


def test_lab_unchanged_registry_order_and_explicit_target() -> None:
    coordinator = HandoffCoordinator(_registry())
    assert coordinator.resolve_target_agent_id(_id_handoff(REFUSED)) == REFUSED
    assert coordinator.resolve_target_agent_id(_cap_handoff()) in {REFUSED, ROUTABLE}


@pytest.mark.parametrize("production_mode", [True, False])
def test_graph_executor_default_coordinator_follows_router_posture(production_mode: bool) -> None:
    from intergrax.runtime.nexus.agent_router import AgentRouter

    registry = _registry()
    executor = GraphExecutor(
        registry,
        router=AgentRouter(registry, production_mode=production_mode),
    )
    assert executor._handoff.production_mode is production_mode
