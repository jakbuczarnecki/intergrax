# © Artur Czarnecki. All rights reserved.

"""ECS-X-POSTURE-HOST: a host-built planner follows the host posture (finding A4-015)."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.host_orchestration_environment_resolution import (
    host_orchestration_planning_spec,
)
from intergrax.applications._shared.orchestration_wiring import (
    OrchestrationWiringContext,
    resolve_nexus_task_planner,
)
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    OrchestrationProfile,
)
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.contracts.host_orchestration_environment import HostOrchestrationPlanningSpec
from intergrax.runtime.execution.host_orchestration_planner_classifier_wiring import resolve_task_planner
from intergrax.runtime.nexus.planning.task_planner import TaskPlanner
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext

pytestmark = pytest.mark.unit

CAPABILITY = "ecsx.host"
REFUSED = "ecsx_host_dev_agent"
ROUTABLE = "ecsx_host_prod_agent"


class _Agent:
    def __init__(self, agent_id: str, state: AgentLifecycleState) -> None:
        self._contract = AgentContract(
            id=agent_id,
            name=agent_id,
            description="ecsx",
            capabilities=[CAPABILITY],
            max_steps=1,
            lifecycle_state=state,
        )

    def get_contract(self) -> AgentContract:
        return self._contract


class _StubLLMAdapter:
    async def generate(self, *args: object, **kwargs: object) -> str:
        return "ok"


def _registry(*, with_routable: bool = True) -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(_Agent(REFUSED, AgentLifecycleState.DEVELOPMENT))  # type: ignore[arg-type]
    if with_routable:
        registry.register(_Agent(ROUTABLE, AgentLifecycleState.PRODUCTION))  # type: ignore[arg-type]
    return registry


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="ecsx", context=TaskContext(capability=CAPABILITY))


def _env(mode: ExecutionMode, *, planner_kind: str | None = None) -> ApplicationEnvironmentProfile:
    base = ApplicationEnvironmentProfile.lab_defaults()
    update: dict[str, object] = {"meta": base.meta.model_copy(update={"execution_mode": mode})}
    if planner_kind is not None:
        update["orchestration_profile"] = OrchestrationProfile(planner_kind=planner_kind)
    return base.model_copy(update=update)


def test_strict_host_planner_selects_the_routable_agent() -> None:
    planner = resolve_nexus_task_planner(_env(ExecutionMode.STRICT))
    assert planner.plan(_task(), _registry()).steps[0].agent_id == ROUTABLE


def test_strict_host_planner_does_not_choose_a_non_routable_only_agent() -> None:
    planner = resolve_nexus_task_planner(_env(ExecutionMode.STRICT))
    assert planner.plan(_task(), _registry(with_routable=False)).steps[0].agent_id is None


def test_lab_host_planner_behaves_as_before() -> None:
    planner = resolve_nexus_task_planner(_env(ExecutionMode.EXPLORATORY))
    assert planner.plan(_task(), _registry()).steps[0].agent_id == REFUSED


def test_engine_planner_branch_carries_the_posture() -> None:
    wiring = OrchestrationWiringContext(llm_adapter=_StubLLMAdapter())  # type: ignore[arg-type]
    strict = resolve_nexus_task_planner(_env(ExecutionMode.STRICT, planner_kind="engine"), wiring_context=wiring)
    lab = resolve_nexus_task_planner(_env(ExecutionMode.EXPLORATORY, planner_kind="engine"), wiring_context=wiring)
    assert strict._fallback.production_mode is True  # type: ignore[attr-defined]  # noqa: SLF001
    assert lab._fallback.production_mode is False  # type: ignore[attr-defined]  # noqa: SLF001


def test_spec_posture_is_derived_from_the_execution_mode() -> None:
    assert host_orchestration_planning_spec(_env(ExecutionMode.STRICT)).production_mode is True
    assert host_orchestration_planning_spec(_env(ExecutionMode.EXPLORATORY)).production_mode is False


def test_resolve_task_planner_passes_the_spec_posture() -> None:
    spec = host_orchestration_planning_spec(_env(ExecutionMode.STRICT))
    planner = resolve_task_planner(spec)
    assert isinstance(planner, TaskPlanner)
    assert planner.production_mode is True


def test_planning_spec_cannot_be_built_without_the_posture() -> None:
    spec = host_orchestration_planning_spec(_env(ExecutionMode.EXPLORATORY))
    with pytest.raises(TypeError, match="production_mode"):
        HostOrchestrationPlanningSpec(  # type: ignore[call-arg]
            planner_kind=spec.planner_kind,
            classifier_kind=spec.classifier_kind,
            multi_agent_order=spec.multi_agent_order,
            coordination_pattern=spec.coordination_pattern,
            intent_routes=spec.intent_routes,
            planner_prompt_id=spec.planner_prompt_id,
            classifier_prompt_id=spec.classifier_prompt_id,
            planner_parse_retries=spec.planner_parse_retries,
            llm_adapter=spec.llm_adapter,
            planner_llm_adapter=spec.planner_llm_adapter,
            graph_topology_source=spec.graph_topology_source,
            delegation_budget=spec.delegation_budget,
        )
