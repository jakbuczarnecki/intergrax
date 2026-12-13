# © Artur Czarnecki. All rights reserved.

"""ECS-X-PRODV-R2: corrections of the production-posture findings POS-2..POS-5 and N2 findings 2..4.

* POS-2: a plan naming a registered agent the production router refuses fails validation;
* POS-3: a production NexusLoop / GraphExecutor refuses a collaborator of another posture at construction;
* POS-4: ``set_retry_policy`` refuses a retry object without a declared posture with a typed error;
* POS-5: a production plan step without any routable agent is refused by the existing plan validation;
* N2-2: the UNSUPPORTED reason tells "registered, not routable in production" from "no agent";
* N2-3: the pin of the context-assembly posture rows reads the whole of ``intergrax/``;
* N2-4: an executor without ``production_mode`` given to a production ``AgentEngine`` raises ``ValueError``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.delegation_authority import ParentExecutionAuthority
from intergrax.contracts.host_orchestration_environment import HostOrchestrationPlanningSpec
from intergrax.contracts.orchestration_enums import MultiAgentOrder
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.runtime.execution.host_orchestration_planner_classifier_wiring import (
    resolve_nexus_task_classifier,
    resolve_nexus_task_planner,
)
from intergrax.runtime.governance.active_execution_authority import (
    bind_active_execution_authority,
    reset_active_execution_authority,
)
from intergrax.runtime.long_running.store import SQLiteTaskCheckpointStore
from intergrax.runtime.nexus.agent_router import AgentRouter
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.execution.graph_executor import GraphExecutor
from intergrax.runtime.nexus.handoff.coordinator import HandoffCoordinator
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.planning.plan_validator import validate_nexus_plan
from intergrax.runtime.nexus.planning.task_planner import NexusPlan, PlanStep, TaskPlanner
from intergrax.runtime.nexus.retry.retry_engine import RetryEngine, RetryPolicy
from intergrax.runtime.nexus.task_classifier import ClassifyingTaskClassifier
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskResult, TaskState
from testing_support.builder import (
    FakeLLMAdapter,
    build_task_for_tests,
    canonical_governed_execution_scope,
    canonical_run_id_for_tests,
)

pytestmark = pytest.mark.unit

CAPABILITY = "ecs.r2.posture"
REPO_ROOT = Path(__file__).resolve().parents[4]


class _Agent:
    def __init__(self, agent_id: str, state: AgentLifecycleState) -> None:
        self._contract = AgentContract(
            id=agent_id,
            name=agent_id,
            description="probe",
            capabilities=[CAPABILITY],
            max_steps=1,
            lifecycle_state=state,
        )

    def get_contract(self) -> AgentContract:
        return self._contract

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        return AgentRunResult(output="ran")

    def can_handle(self, task: TaskEnvelope) -> CapabilityMatchResult:
        return CapabilityMatchResult(matched=True, score=1.0, reason="probe")


def _dev_registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(_Agent("r2_dev", AgentLifecycleState.DEVELOPMENT))
    return registry


def _mixed_registry() -> AgentRegistry:
    registry = _dev_registry()
    registry.register(_Agent("r2_prod", AgentLifecycleState.PRODUCTION))
    return registry


def _durable(tmp_path: Path) -> SQLiteTaskCheckpointStore:
    """A durable checkpoint store with terminal capability, local SQLite, no vendor."""
    return SQLiteTaskCheckpointStore(db_path=tmp_path / "r2_checkpoints.db")


def _loop(registry: AgentRegistry, *, production_mode: bool, **extra: object) -> NexusLoop:
    return NexusLoop(
        registry,
        production_mode=production_mode,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
        **extra,  # type: ignore[arg-type]
    )


async def _handle(loop: NexusLoop, seed: str, *, capability: str | None) -> TaskResult:
    task = build_task_for_tests(seed=seed, tenant_id="t1", user_id="u1", message="r2")
    if capability is not None:
        task = task.model_copy(update={"context": TaskContext(capability=capability)})
    with canonical_governed_execution_scope(seed, governance_tenant_id="t1", governance_principal_id="u1"):
        token = bind_active_execution_authority(ParentExecutionAuthority.unrestricted_root())
        try:
            return await loop.handle_task(task, run_id=canonical_run_id_for_tests(seed))
        finally:
            reset_active_execution_authority(token)


class _ScriptedPlanner:
    """A planner that declares the production posture and returns a fixed plan."""

    production_mode = True

    def __init__(self, steps: list[PlanStep]) -> None:
        self._steps = steps

    def plan(self, task: Task, registry: object) -> NexusPlan:
        return NexusPlan(task_id=task.task_id, classification="single_agent_default", steps=self._steps)


# --- POS-2: plan validation follows the posture ---------------------------------------------------------


def _plan(*steps: PlanStep) -> NexusPlan:
    return NexusPlan(task_id="t", classification="single_agent_default", steps=list(steps))


def test_validator_refuses_a_registered_agent_the_production_router_refuses() -> None:
    registry = _dev_registry()
    plan = _plan(PlanStep(step_id="s1", agent_id="r2_dev"))
    assert validate_nexus_plan(plan, registry) == []
    assert validate_nexus_plan(plan, registry, production_mode=True) == [
        "step 's1': agent_id 'r2_dev' is registered but not routable in production",
    ]
    assert validate_nexus_plan(plan, _mixed_registry(), production_mode=True) != []
    ok = _plan(PlanStep(step_id="s1", agent_id="r2_prod"))
    assert validate_nexus_plan(ok, _mixed_registry(), production_mode=True) == []
    unknown = _plan(PlanStep(step_id="s1", agent_id="nope"))
    assert validate_nexus_plan(unknown, registry, production_mode=True) == ["step 's1': unknown agent_id 'nope'"]


@pytest.mark.asyncio
async def test_production_loop_fails_a_plan_that_names_a_non_routable_agent(tmp_path: Path) -> None:
    planner = _ScriptedPlanner([PlanStep(step_id="s1", agent_id="r2_dev")])
    loop = _loop(_mixed_registry(), production_mode=True, planner=planner, checkpoint_store=_durable(tmp_path))
    result = await _handle(loop, "r2-pos2", capability=None)
    assert result.state is TaskState.FAILED
    assert result.summary.validation.valid is False
    assert result.summary.validation.errors == [
        "step 's1': agent_id 'r2_dev' is registered but not routable in production",
    ]


# --- POS-5: a step without a routable agent is refused by the same validation ---------------------------


def test_production_planner_without_routable_agent_emits_a_step_the_validator_refuses() -> None:
    registry = _dev_registry()
    task = Task(tenant_id="t1", user_id="u1", message="r2")
    plan = TaskPlanner(production_mode=True).plan(task, registry)
    assert plan.steps[0].agent_id is None
    assert validate_nexus_plan(plan, registry, production_mode=True) == [
        "step 'step_1': no agent is routable in production for a step without agent_id",
    ]
    assert validate_nexus_plan(plan, registry) == []


@pytest.mark.asyncio
async def test_production_loop_reports_a_planner_step_without_routable_agent(tmp_path: Path) -> None:
    loop = _loop(_dev_registry(), production_mode=True, checkpoint_store=_durable(tmp_path))
    result = await _handle(loop, "r2-pos5", capability=None)
    assert result.state is TaskState.FAILED
    assert result.summary.validation.errors == [
        "step 'step_1': no agent is routable in production for a step without agent_id",
    ]


# --- POS-3: contradictory posture is refused at construction in production --------------------------------


def test_graph_executor_refuses_a_non_production_retry_engine_under_a_production_router() -> None:
    registry = _mixed_registry()
    router = AgentRouter(registry, production_mode=True)
    with pytest.raises(
        ValueError,
        match=r"GraphExecutor with production_mode=True refuses retry engine RetryEngine "
        r"that has production_mode=False; build it with production_mode=True\.",
    ):
        GraphExecutor(registry, router=router, retry_engine=RetryEngine(registry))
    with pytest.raises(ValueError, match="refuses handoff coordinator HandoffCoordinator"):
        GraphExecutor(registry, router=router, handoff_coordinator=HandoffCoordinator(registry))
    GraphExecutor(
        registry,
        router=router,
        retry_engine=RetryEngine(registry, production_mode=True),
        handoff_coordinator=HandoffCoordinator(registry, production_mode=True),
    )


def test_graph_executor_non_production_composition_is_unchanged() -> None:
    registry = _mixed_registry()
    GraphExecutor(registry, retry_engine=RetryEngine(registry, production_mode=True))
    GraphExecutor(registry, router=AgentRouter(registry, production_mode=False), retry_engine=RetryEngine(registry))


def test_nexus_loop_refuses_a_collaborator_of_another_posture_in_production() -> None:
    registry = _mixed_registry()
    for key, supplied, role in (
        ("planner", TaskPlanner(), "planner TaskPlanner"),
        ("retry_engine", RetryEngine(registry), "retry engine RetryEngine"),
        ("classifier", ClassifyingTaskClassifier(registry), "classifier ClassifyingTaskClassifier"),
    ):
        with pytest.raises(
            ValueError,
            match=rf"NexusLoop with production_mode=True refuses {role} that has production_mode=False; "
            r"build it with production_mode=True\.",
        ):
            _loop(registry, production_mode=True, **{key: supplied})


def test_nexus_loop_refuses_a_collaborator_that_declares_no_posture_in_production() -> None:
    class _Bare:
        def plan(self, task: Task, registry: object) -> NexusPlan:
            return NexusPlan(task_id=task.task_id, classification="x")

    with pytest.raises(ValueError, match="refuses planner _Bare that declares no production_mode"):
        _loop(_mixed_registry(), production_mode=True, planner=_Bare())


def test_nexus_loop_non_production_accepts_any_collaborator_as_before() -> None:
    registry = _mixed_registry()
    _loop(
        registry,
        production_mode=False,
        planner=TaskPlanner(production_mode=True),
        retry_engine=RetryEngine(registry, production_mode=True),
        classifier=ClassifyingTaskClassifier(registry, production_mode=True),
    )
    _loop(registry, production_mode=False, planner=TaskPlanner(), retry_engine=RetryEngine(registry))


def _spec(*, kind: str, planner_kind: str | None, production_mode: bool) -> HostOrchestrationPlanningSpec:
    return HostOrchestrationPlanningSpec(
        planner_kind=planner_kind,
        classifier_kind=kind,
        multi_agent_order=MultiAgentOrder.REGISTRY,
        coordination_pattern=None,
        intent_routes=(),
        planner_prompt_id="p",
        classifier_prompt_id="c",
        planner_parse_retries=0,
        llm_adapter=FakeLLMAdapter(fixed_text="{}"),
        planner_llm_adapter=None,
        graph_topology_source=None,
        delegation_budget=None,
        production_mode=production_mode,
    )


@pytest.mark.parametrize("classifier_kind", ["default", "rules", "llm"])
@pytest.mark.parametrize("planner_kind", [None, "engine"])
def test_host_composed_production_collaborators_are_accepted(classifier_kind: str, planner_kind: str | None) -> None:
    """Every product composition resolves through the host spec posture; none of them is refused."""
    registry = _mixed_registry()
    spec = _spec(kind=classifier_kind, planner_kind=planner_kind, production_mode=True)
    classifier = resolve_nexus_task_classifier(registry, spec)
    planner = resolve_nexus_task_planner(spec)
    assert classifier.production_mode is True  # type: ignore[attr-defined]
    assert planner.production_mode is True  # type: ignore[attr-defined]
    _loop(registry, production_mode=True, classifier=classifier, planner=planner)


# --- POS-4: typed refusal for a retry object that is no RetryEngine --------------------------------------


def test_set_retry_policy_refuses_a_retry_object_without_a_declared_posture() -> None:
    class _DuckRetry:
        def decide(self, *args: object, **kwargs: object) -> None:
            return None

    registry = _dev_registry()
    executor = GraphExecutor(registry, retry_engine=_DuckRetry())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"set_retry_policy needs a retry engine that declares production_mode"):
        executor.set_retry_policy(RetryPolicy(max_retries=1))
    kept = GraphExecutor(registry, retry_engine=RetryEngine(registry))
    kept.set_retry_policy(RetryPolicy(max_retries=1))
    assert kept._retry_engine.production_mode is False  # noqa: SLF001


# --- N2-2: the UNSUPPORTED reason ------------------------------------------------------------------------


def test_unsupported_reason_tells_non_routable_from_unregistered() -> None:
    registry = _dev_registry()
    production = ClassifyingTaskClassifier(registry, production_mode=True)
    task = Task(tenant_id="t1", user_id="u1", message="r2", context=TaskContext(capability=CAPABILITY))
    assert production.classify(task).runtime.classification.unsupported_reason == (
        f"capability {CAPABILITY!r}: agents ['r2_dev'] are registered but not routable in production"
    )
    other = Task(tenant_id="t1", user_id="u1", message="r2", context=TaskContext(capability="ecs.r2.absent"))
    assert production.classify(other).runtime.classification.unsupported_reason == (
        "no agent for capability 'ecs.r2.absent'"
    )


@pytest.mark.asyncio
async def test_nexus_loop_reports_the_production_unsupported_reason(tmp_path: Path) -> None:
    loop = _loop(_dev_registry(), production_mode=True, checkpoint_store=_durable(tmp_path))
    result = await _handle(loop, "r2-n22", capability=CAPABILITY)
    assert result.state is TaskState.FAILED
    assert result.summary.validation.errors == [
        f"capability {CAPABILITY!r}: agents ['r2_dev'] are registered but not routable in production",
    ]
    lab = await _handle(_loop(_dev_registry(), production_mode=False), "r2-n22-lab", capability="ecs.r2.absent")
    assert lab.summary.validation.errors == ["no agent for capability 'ecs.r2.absent'"]


# --- N2-4: executor without the posture ------------------------------------------------------------------


def test_production_agent_engine_refuses_an_executor_that_declares_no_posture() -> None:
    class _Bare:
        pass

    with pytest.raises(ValueError, match="production_mode requires a UAEP executor built with production_mode=True"):
        AgentEngine(_dev_registry(), production_mode=True, uaep_executor=_Bare())  # type: ignore[arg-type]
    AgentEngine(_dev_registry(), production_mode=False, uaep_executor=_Bare())  # type: ignore[arg-type]


# --- N2-3: the pin for rows 20/21 over the whole of intergrax/ ---------------------------------------------


def context_posture_reads(tree: ast.AST) -> list[str]:
    """Reads of the context-assembly runtime configuration posture in one module.

    A reader must reach ``ContextEngineRuntimeConfig.production_mode`` through the ``runtime_config``
    attribute of a ``ContextAssemblyRuntime`` (``<x>.runtime_config.production_mode``), or through a name
    bound from that attribute (``cfg = <x>.runtime_config`` then ``cfg.production_mode``). Both shapes are
    found in any module, so the scope is every product module, not a list of directories.
    """
    hits: list[str] = []
    aliases: set[str] = set()
    for node in ast.walk(tree):
        value = node.value if isinstance(node, ast.Assign) else None
        if isinstance(node, ast.Assign) and isinstance(value, ast.Attribute) and value.attr == "runtime_config":
            aliases.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Attribute) and node.attr == "production_mode"):
            continue
        owner = node.value
        if isinstance(owner, ast.Attribute) and owner.attr == "runtime_config":
            hits.append("runtime_config.production_mode")
        elif isinstance(owner, ast.Name) and owner.id in aliases:
            hits.append(f"{owner.id}.production_mode (alias of runtime_config)")
    return hits


def test_context_posture_pin_finds_every_reader_shape() -> None:
    """Seeded negative: a reader anywhere, in either shape, is found."""
    direct = ast.parse("def f(ctx):\n    return ctx.runtime.runtime_config.production_mode\n")
    assert context_posture_reads(direct) == ["runtime_config.production_mode"]
    aliased = ast.parse("def f(ctx):\n    cfg = ctx.runtime.runtime_config\n    return cfg.production_mode\n")
    assert context_posture_reads(aliased) == ["cfg.production_mode (alias of runtime_config)"]
    other = ast.parse("def f(config):\n    return config.production_mode\n")
    assert context_posture_reads(other) == []


def test_no_product_module_reads_the_context_assembly_runtime_posture() -> None:
    """Rows 20, 21: the whole of ``intergrax/`` is read, so a reader outside the old three directories is found."""
    hits: list[tuple[str, str]] = []
    for path in sorted((REPO_ROOT / "intergrax").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if "/tests/" in rel or "/__pycache__/" in rel:
            continue
        text = path.read_text(encoding="utf-8")
        if "runtime_config" not in text:
            continue
        hits.extend((rel, read) for read in context_posture_reads(ast.parse(text)))
    assert hits == []
