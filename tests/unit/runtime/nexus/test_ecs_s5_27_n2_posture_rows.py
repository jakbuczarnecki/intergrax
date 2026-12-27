# © Artur Czarnecki. All rights reserved.

"""ECS-S5-27-N2 (EQOA-A4-015): the remaining class-R rows, settled one by one.

Propagated rows (a production host reached the code with the default ``False``):

* rows 16, 19: the UAEP kernel session of a ``production_mode=True`` NexusLoop carries the posture;
* rows 37, 38: the task classifiers query the registry with the posture of the loop or host spec.

Kept rows (default stays, the reason is pinned so a change turns the test red):

* row 16 default: every product ``StepKernelContext`` construction states its posture, one lab golden
  path excepted;
* rows 20, 21: nothing reads ``production_mode`` from the context assembly runtime configuration;
* rows 8, 46 resolvers: callers that omit the posture are an exact, named set.

Rows 8 and 46 as host wiring (ambient environment path of a STRICT host) are not decided here.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from intergrax.contracts.agent_contract_meta import AgentContract
from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.capability import CapabilityMatchResult
from intergrax.contracts.host_orchestration_environment import HostOrchestrationPlanningSpec
from intergrax.contracts.orchestration_enums import MultiAgentOrder
from intergrax.contracts.task_envelope import TaskEnvelope
from intergrax.runtime.execution.host_orchestration_planner_classifier_wiring import (
    resolve_nexus_task_classifier,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.nexus.agents.agent_engine import AgentEngine
from intergrax.runtime.nexus.agents.uaep_step_bridge import _runtime_request_identity, build_kernel_session
from intergrax.runtime.nexus.context.context_manager import ContextManager
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.nexus.retry.retry_engine import RetryPolicy
from intergrax.runtime.nexus.task_classifier import ClassifyingTaskClassifier, TaskClassification
from intergrax.runtime.nexus.uaep.uaep_executor import UAEPBlockedError, UAEPExecutor
from intergrax.runtime.policy.policy_engine import PolicyEngine
from intergrax.runtime.policy.pre_model_policy_errors import PreModelPolicyConfigurationError
from intergrax.runtime.policy.pre_model_principal import principal_id_from_request_identity
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.builder import (
    FakeLLMAdapter,
    build_runtime_request_for_tests,
    canonical_governed_execution_scope,
)

pytestmark = pytest.mark.unit

CAPABILITY = "ecs.n2.posture"
REPO_ROOT = Path(__file__).resolve().parents[4]
PRODUCT_ROOTS = ("intergrax", "agents", "applications")


class _DevAgent:
    """Lab-state agent: routable only when the posture is not production."""

    def __init__(self) -> None:
        self._contract = AgentContract(
            id="ecs_n2_dev_agent",
            name="ECS N2 dev agent",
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


def _registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(_DevAgent())
    return registry


def _loop(*, production_mode: bool) -> NexusLoop:
    return NexusLoop(
        _registry(),
        production_mode=production_mode,
        retry_policy=RetryPolicy(max_retries=0),
        max_run_retries=0,
        disable_execution_continuation=True,
        disable_human_decision_persistence=True,
        disable_task_memory_persistence=True,
        disable_runtime_event_persistence=True,
        context_manager=ContextManager(context_engine=MagicMock(), llm_adapter=MagicMock()),
    )


def _task() -> Task:
    return Task(tenant_id="t1", user_id="u1", message="n2", context=TaskContext(capability=CAPABILITY))


def _spec(*, kind: str, production_mode: bool) -> HostOrchestrationPlanningSpec:
    return HostOrchestrationPlanningSpec(
        planner_kind=None,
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


# --- rows 16, 19: kernel session posture ------------------------------------------------------------


@pytest.mark.parametrize("production_mode", [True, False])
def test_loop_posture_reaches_the_uaep_executor_and_the_classifier(production_mode: bool) -> None:
    loop = _loop(production_mode=production_mode)
    assert loop.agent_engine.uaep_executor.production_mode is production_mode
    assert loop._classifier.production_mode is production_mode  # noqa: SLF001


def test_agent_engine_builds_its_default_executor_with_its_posture() -> None:
    # OPD-134: the default executor has no context assembly, so the strict posture refuses it at build.
    with pytest.raises(UAEPBlockedError, match="missing: context_engine, llm_adapter"):
        AgentEngine(_registry(), production_mode=True)
    assert AgentEngine(_registry()).uaep_executor.production_mode is False


def test_production_agent_engine_refuses_an_executor_without_the_posture() -> None:
    with pytest.raises(ValueError, match="production_mode"):
        AgentEngine(_registry(), production_mode=True, uaep_executor=UAEPExecutor())
    engine = AgentEngine(
        _registry(),
        production_mode=True,
        uaep_executor=UAEPExecutor(
            production_mode=True,
            context_engine=MagicMock(),
            llm_adapter=FakeLLMAdapter(fixed_text="x"),
        ),
    )
    assert engine.uaep_executor.production_mode is True


def test_kernel_session_of_a_production_executor_refuses_without_governance_identity() -> None:
    """A production posture without the host governance identity must refuse, not fall back."""
    with canonical_governed_execution_scope("n2-kernel"):
        request = build_runtime_request_for_tests(
            seed="n2-kernel",
            tenant_id="t1",
            user_id="u1",
            session_id="s1",
            agent_id="ecs_n2_dev_agent",
            message="probe",
        )
        kwargs: dict[str, Any] = {
            "agent_id": "a",
            "run_id": "r",
            "task_id": "t",
            "tenant_id": "t1",
            "max_steps": 1,
            "policy_engine": PolicyEngine(),
            "request": request,
        }
        # Non-production composition is unchanged: no governance identity is needed.
        assert build_kernel_session(**kwargs).production_mode is False
        with pytest.raises(PreModelPolicyConfigurationError, match="governance identity"):
            build_kernel_session(**kwargs, production_mode=True)
        token = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(
                tenant_id="t1",
                workspace_id=request.workspace_id or "w1",
                principal_id=principal_id_from_request_identity(_runtime_request_identity(request)),
            ),
        )
        try:
            assert build_kernel_session(**kwargs, production_mode=True).production_mode is True
        finally:
            reset_active_execution_governance_identity(token)


# --- rows 37, 38: classifier posture ----------------------------------------------------------------


def test_production_classifier_does_not_count_an_agent_its_router_refuses() -> None:
    registry = _registry()
    default = ClassifyingTaskClassifier(registry).classify(_task())
    assert default.runtime.classification.value != TaskClassification.UNSUPPORTED.value
    production = ClassifyingTaskClassifier(registry, production_mode=True).classify(_task())
    assert production.runtime.classification.value == TaskClassification.UNSUPPORTED.value


@pytest.mark.parametrize("production_mode", [True, False])
def test_host_planning_spec_posture_reaches_every_classifier_kind(production_mode: bool) -> None:
    registry = _registry()
    default = resolve_nexus_task_classifier(registry, _spec(kind="default", production_mode=production_mode))
    rules = resolve_nexus_task_classifier(registry, _spec(kind="rules", production_mode=production_mode))
    llm = resolve_nexus_task_classifier(registry, _spec(kind="llm", production_mode=production_mode))
    assert default.production_mode is production_mode  # type: ignore[attr-defined]
    assert rules._inner.production_mode is production_mode  # type: ignore[attr-defined]  # noqa: SLF001
    assert llm._rules._inner.production_mode is production_mode  # type: ignore[attr-defined]  # noqa: SLF001


# --- static pins for the kept rows --------------------------------------------------------------------


class _CallFinder(ast.NodeVisitor):
    def __init__(self, name: str, rel: str) -> None:
        self._name = name
        self._rel = rel
        self._stack: list[str] = []
        self.found: list[tuple[str, str, frozenset[str]]] = []

    def _enter(self, node: ast.AST, label: str) -> None:
        self._stack.append(label)
        self.generic_visit(node)
        self._stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._enter(node, node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._enter(node, node.name)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        target = node.func
        called = target.id if isinstance(target, ast.Name) else target.attr if isinstance(target, ast.Attribute) else ""
        if called == self._name:
            where = self._stack[-1] if self._stack else "<module>"
            self.found.append((self._rel, where, frozenset(k.arg or "" for k in node.keywords)))
        self.generic_visit(node)


def _calls(name: str) -> list[tuple[str, str, frozenset[str]]]:
    """``(relative path, innermost function, keyword names)`` of every product call to ``name``."""
    found: list[tuple[str, str, frozenset[str]]] = []
    for root in PRODUCT_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if "/tests/" in rel or "/__pycache__/" in rel:
                continue
            text = path.read_text(encoding="utf-8")
            if name not in text:
                continue
            finder = _CallFinder(name, rel)
            finder.visit(ast.parse(text))
            found.extend(finder.found)
    return found


def test_build_kernel_session_has_one_product_caller_and_it_states_the_posture() -> None:
    calls = [c for c in _calls("build_kernel_session") if not c[0].endswith("uaep_step_bridge.py")]
    assert [(c[0], c[1]) for c in calls] == [("intergrax/runtime/nexus/uaep/uaep_executor.py", "execute")]
    assert all("production_mode" in c[2] for c in calls)


def test_step_kernel_context_constructions_state_the_posture_except_one_lab_golden_path() -> None:
    """Row 16 default: a new construction without the posture, or a new lab exception, turns this red."""
    without = {(c[0], c[1]) for c in _calls("StepKernelContext") if "production_mode" not in c[2]}
    assert without == {
        ("intergrax/applications/_shared/uc11_compliance_golden.py", "run_uc11_kernel_happy_path_step"),
    }


def test_context_assembly_runtime_config_posture_is_never_read() -> None:
    """Rows 20, 21: the two hard-coded ``False`` sites lose nothing while no assembly code reads the posture.

    The day a reader of ``production_mode`` appears under the context assembly code, this test turns red
    and the two sites must take the posture from the host (ContextManager / UAEP executor) instead.
    """
    scanned = [
        *sorted((REPO_ROOT / "intergrax" / "context").rglob("*.py")),
        *sorted((REPO_ROOT / "intergrax" / "runtime" / "nexus" / "context").rglob("*.py")),
        REPO_ROOT / "intergrax" / "runtime" / "wiring" / "context_runtime_bridge.py",
    ]
    hits: list[tuple[str, str]] = []
    for path in scanned:
        rel = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "production_mode":
                hits.append((rel, "attribute"))
            elif isinstance(node, ast.keyword) and node.arg == "production_mode":
                hits.append((rel, "keyword"))
            elif isinstance(node, ast.Constant) and node.value == "production_mode":
                hits.append((rel, "string"))
    assert sorted(hits) == [
        ("intergrax/runtime/nexus/context/context_manager.py", "keyword"),
        ("intergrax/runtime/nexus/context/uaep_assemble.py", "keyword"),
    ]


def test_persistence_resolver_callers_without_the_posture_are_a_named_set() -> None:
    """Rows 8, 46 resolvers: only NexusLoop (the host with a posture) omits no posture; the rest is named."""
    for name, expected_without in (
        (
            "resolve_runtime_event_persistence",
            {
                ("intergrax/debug/store.py", "open_runtime_event_persistence"),
                ("intergrax/runtime/nexus/observability_wiring.py", "wire_nexus_observability"),
                (
                    "intergrax/runtime/persistence/integration_profile_wiring.py",
                    "open_runtime_event_store_from_profile",
                ),
            },
        ),
        (
            "resolve_task_memory_persistence",
            {
                ("intergrax/applications/_shared/task_memory_wiring.py", "wire_task_memory"),
                ("intergrax/debug/store.py", "open_task_memory_persistence"),
            },
        ),
    ):
        calls = _calls(name)
        without = {(c[0], c[1]) for c in calls if "production_mode" not in c[2]}
        with_posture = {(c[0], c[1]) for c in calls if "production_mode" in c[2]}
        assert without == expected_without, name
        assert with_posture == {("intergrax/runtime/nexus/nexus_loop.py", "__init__")}, name
