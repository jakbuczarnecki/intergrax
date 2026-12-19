# © Artur Czarnecki. All rights reserved.

"""Behavioural probe for EQOA-A4-015 (ECS-S5-27-DW1): where a production_mode NexusLoop loses the posture.

The 14 class-R hits of the ECS-S5-15 classification (rows 8, 16, 19, 20, 21, 24, 25, 33, 34, 37, 38,
41, 42, 46) are static reachability facts. This probe runs a ``production_mode=True`` NexusLoop and
OBSERVES the posture its composed parts actually pass. It is a characterization, not a verdict:

* it fixes no product behaviour and decides no posture (propagate or accept as non-strict path);
* the ``OBSERVED_*`` constants pin what is seen today, so a change that propagates the posture must
  update them in the same change, and a silent drift in either direction fails here;
* the first group (router and engine) is the control: the posture IS propagated there.

Rows 20 and 21 (context manager and UAEP assemble hard-coded ``False``) are not exercised here; they are
pinned by the TRACE-X P4 composition registry and by ``test_ecs_s5_27_n2_posture_rows.py``. Rows 8 and 46
(host path that resolves the ambient task memory and runtime event paths) stay open for an Operator
decision: the two ``OBSERVED_*_AMBIENT_*`` constants below stay True on purpose.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.task_memory_wiring import wire_task_memory_from_profile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_RUNTIME_EVENTS_DB,
    ENV_TASK_MEMORY_DB,
)
from intergrax.runtime.events import store as events_store_module
from intergrax.runtime.events.store import resolve_runtime_event_persistence
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.agent_router import AgentRoutingError
from intergrax.runtime.nexus.agents.uaep_step_bridge import _runtime_request_identity
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.nexus_llm_plan_builder import build_nexus_plan_from_llm
from intergrax.runtime.nexus.planning.task_planner import TaskPlanner
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.nexus.uaep import uaep_executor as uaep_executor_module
from intergrax.runtime.policy.pre_model_principal import principal_id_from_request_identity
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task_memory.store import TaskMemoryPersistenceNotConfiguredError
from testing_support.builder import (
    FakeLLMAdapter,
    build_runtime_request_for_tests,
    canonical_governed_execution_scope,
)

pytestmark = pytest.mark.unit

CAPABILITY = "dw1.probe"

# Observed at the ECS-S5-27-DW1 revision (see DW1_A4_015_*.md). A fix that propagates the posture flips these.
OBSERVED_KERNEL_SESSION_PRODUCTION_MODE = True  # rows 16, 19: propagated by ECS-S5-27-N2
OBSERVED_REGISTRY_DEFAULT_QUERY_POSTURE = True  # rows 37, 38 (classifier): propagated by ECS-S5-27-N2
OBSERVED_PLANNER_RETRY_QUERY_POSTURE = True  # rows 33, 34, 41, 42: propagated by ECS-X-POSTURE
OBSERVED_LLM_PLAN_BUILDER_POSTURE = False  # rows 24, 25
OBSERVED_STRICT_PROFILE_TASK_MEMORY_READS_AMBIENT_ENV = False  # row 46: refused by ECS-S5-42-A4B (option B)
OBSERVED_DEFAULT_CALL_SHAPE_READS_AMBIENT_RUNTIME_EVENTS_ENV = True  # row 8


class _DevAgent:
    """Lab-state agent (lifecycle development): routable only when the posture is not production."""

    def __init__(self) -> None:
        self._contract = AgentContract(
            id="dw1_dev_agent",
            name="DW1 dev agent",
            description="probe",
            capabilities=[CAPABILITY],
            max_steps=1,
            lifecycle_state=AgentLifecycleState.DEVELOPMENT,
        )

    def get_contract(self) -> AgentContract:
        return self._contract

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        return AgentRunResult(output="ran")

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return CapabilityMatchResult(matched=True, score=1.0, reason="probe")


class _RecordingRegistry(AgentRegistry):
    """Real registry that records the ``production_mode`` of every routability query it receives."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, bool]] = []

    def is_routable(self, agent_id: str, *, production_mode: bool = False) -> bool:
        self.calls.append(("is_routable", production_mode))
        return super().is_routable(agent_id, production_mode=production_mode)

    def list_routable_agent_ids(self, *, production_mode: bool = False) -> list[str]:
        self.calls.append(("list_routable_agent_ids", production_mode))
        return super().list_routable_agent_ids(production_mode=production_mode)

    def find_by_capability(self, capability: str, *, production_mode: bool = False) -> Any:
        self.calls.append(("find_by_capability", production_mode))
        return super().find_by_capability(capability, production_mode=production_mode)

    def postures(self, method: str) -> set[bool]:
        return {posture for name, posture in self.calls if name == method}


def _production_loop(registry: AgentRegistry) -> NexusLoop:
    return NexusLoop(
        registry,
        production_mode=True,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
    )


def _task(seed: str) -> Task:
    return Task(
        tenant_id="t1",
        user_id="u1",
        message=seed,
        context=TaskContext(capability=CAPABILITY),
    )


@pytest.fixture
def probe() -> Iterator[tuple[NexusLoop, _RecordingRegistry]]:
    registry = _RecordingRegistry()
    registry.register(_DevAgent())
    registry.calls.clear()
    yield _production_loop(registry), registry


def test_control_router_applies_the_loop_posture(probe: tuple[NexusLoop, _RecordingRegistry]) -> None:
    """Control: the loop's router enforces production routing, the lab-state agent is refused."""
    loop, registry = probe
    assert loop.production_mode is True
    registry.calls.clear()
    with canonical_governed_execution_scope("dw1-router"), pytest.raises(AgentRoutingError):
        loop.agent_router.route(_task("dw1-router"))
    assert True in registry.postures("is_routable")
    assert False not in registry.postures("is_routable")


def test_planner_classifier_and_retry_query_the_registry_with_the_default_posture(
    probe: tuple[NexusLoop, _RecordingRegistry],
) -> None:
    """Planner, classifier and retry (rows 33, 34, 37, 38, 41, 42) follow the loop posture."""
    loop, registry = probe
    task = _task("dw1-default-query")

    registry.calls.clear()
    plan = loop._planner.plan(task, registry)  # noqa: SLF001
    assert registry.postures("find_by_capability") == {OBSERVED_PLANNER_RETRY_QUERY_POSTURE}
    planned_agent = plan.steps[0].agent_id

    registry.calls.clear()
    classified = loop._classifier.classify(task)  # noqa: SLF001
    assert classified is task
    # The capability check follows the loop posture; the UNSUPPORTED reason (ECS-X-PRODV-R2) additionally
    # reads the non-production matches (posture False) to tell "registered but not routable" apart.
    assert registry.postures("find_by_capability") == {OBSERVED_REGISTRY_DEFAULT_QUERY_POSTURE, False}

    registry.calls.clear()
    alternate = loop._retry_engine._find_alternate_agent(task, excluded=set())  # noqa: SLF001
    assert registry.postures("find_by_capability") == {OBSERVED_PLANNER_RETRY_QUERY_POSTURE}

    # The only agent is one the loop's own router refuses: planner and retry no longer pick it.
    assert planned_agent != "dw1_dev_agent"
    assert alternate is None
    with canonical_governed_execution_scope("dw1-consequence"), pytest.raises(AgentRoutingError):
        loop.agent_router.route(_task("dw1-consequence"))


def test_llm_plan_builder_lists_routable_agents_with_a_hard_coded_posture(
    probe: tuple[NexusLoop, _RecordingRegistry],
) -> None:
    """Rows 24, 25: the host orchestration planner path passes ``production_mode=False`` itself."""
    _loop, registry = probe
    registry.calls.clear()
    build_nexus_plan_from_llm(
        _task("dw1-llm-plan"),
        registry,
        FakeLLMAdapter(fixed_text="{}"),
        fallback=TaskPlanner(),
    )
    assert registry.postures("list_routable_agent_ids") == {OBSERVED_LLM_PLAN_BUILDER_POSTURE}


@pytest.mark.asyncio
async def test_uaep_kernel_session_of_a_production_loop_carries_the_loop_posture(
    probe: tuple[NexusLoop, _RecordingRegistry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows 16, 19: ``UAEPExecutor.execute`` builds the kernel session with the loop posture."""
    loop, _registry = probe
    seen: list[bool] = []
    real = uaep_executor_module.build_kernel_session

    class _Stop(Exception):
        pass

    def _spy(**kwargs: Any) -> Any:
        ctx = real(**kwargs)
        seen.append(bool(ctx.production_mode))
        raise _Stop

    monkeypatch.setattr(uaep_executor_module, "build_kernel_session", _spy)
    agent = _DevAgent()
    with canonical_governed_execution_scope("dw1-kernel"):
        request = build_runtime_request_for_tests(
            seed="dw1-kernel",
            tenant_id="t1",
            user_id="u1",
            session_id="s1",
            agent_id="dw1_dev_agent",
            message="probe",
        )
        # A production kernel session needs the host governance identity (the runtime binds it when admitted).
        token = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(
                tenant_id="t1",
                workspace_id=request.workspace_id or "w1",
                principal_id=principal_id_from_request_identity(_runtime_request_identity(request)),
            ),
        )
        try:
            with pytest.raises(_Stop):
                await loop.agent_engine.uaep_executor.execute(agent, request)  # type: ignore[arg-type]
        finally:
            reset_active_execution_governance_identity(token)
    assert loop.production_mode is True
    assert seen == [OBSERVED_KERNEL_SESSION_PRODUCTION_MODE]


def test_strict_profile_task_memory_wiring_reads_the_ambient_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 46: host wiring resolves task memory with the default posture (contrast NT-FC1-16)."""
    ambient = tmp_path / "ambient_task_memory.db"
    monkeypatch.setenv(ENV_TASK_MEMORY_DB, str(ambient))
    strict = ApplicationEnvironmentProfile.lab_defaults(profile_id="dw1.strict").model_copy(
        update={"execution_mode": ExecutionMode.STRICT},
    )
    reads_ambient = True
    try:
        wiring = wire_task_memory_from_profile(strict)
        reads_ambient = wiring.store is not None and wiring.db_path == ambient
    except TaskMemoryPersistenceNotConfiguredError:
        reads_ambient = False
    assert reads_ambient is OBSERVED_STRICT_PROFILE_TASK_MEMORY_READS_AMBIENT_ENV


def test_default_call_shape_of_runtime_event_wiring_reads_the_ambient_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Row 8: ``resolve_runtime_event_persistence(db_path=<resolved>)`` as the wiring calls it, no posture."""
    ambient = tmp_path / "ambient_runtime_events.db"
    monkeypatch.setenv(ENV_RUNTIME_EVENTS_DB, str(ambient))
    path = events_store_module.resolve_runtime_events_db_path(None)
    default_shape = resolve_runtime_event_persistence(db_path=path)
    assert (
        default_shape is not None and Path(str(path)) == ambient
    ) is OBSERVED_DEFAULT_CALL_SHAPE_READS_AMBIENT_RUNTIME_EVENTS_ENV  # noqa: E501
    # control: with the posture the same environment is refused
    from intergrax.runtime.events.store import RuntimeEventPersistenceNotConfiguredError

    with pytest.raises(RuntimeEventPersistenceNotConfiguredError):
        resolve_runtime_event_persistence(production_mode=True)
