# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""T-IGX-119-B: admitted bundle provenance on pre-LLM policy decisions."""

from __future__ import annotations

import ast
import inspect
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.host_orchestration_backend_spec_builder import (
    build_host_orchestration_loop_init_spec_from_environment,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_identity import mint_run_id, mint_task_id
from intergrax.contracts.runtime_policy import PolicyDecision
from intergrax.contracts.runtime_policy_bundle import (
    ImmutableRuntimePolicyBundle,
    build_immutable_runtime_policy_bundle,
)
from intergrax.contracts.runtime_policy_context import PreModelPhase, PreModelPolicyContext
from intergrax.runtime.execution.environment_orchestration_materialization import (
    materialize_host_orchestration_backend,
)
from intergrax.runtime.execution.host_orchestration_loop_init_spec import HostOrchestrationLoopInitSpec
from intergrax.runtime.governance.governance_evidence_persistence import (
    RuntimeEventGovernanceEvidencePersistence,
)
from intergrax.runtime.governance.governance_evidence_recorder import GovernanceEvidenceRecorder
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.observability.reconstruction.policy_provenance_projection import (
    project_policy_decision_provenance,
)
from intergrax.runtime.policy.policy_engine import PolicyEngine
from intergrax.runtime.policy.runtime_policy_engine import RuntimePolicyEngine
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext
from testing_support.nexus_hitl_test_agent import NexusBasicHitlTestAgent
from testing_support.nexus_lab_task_execution import run_lab_nexus_task

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_ISSUED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _bundle() -> ImmutableRuntimePolicyBundle:
    return build_immutable_runtime_policy_bundle(
        bundle_id="bundle.pre-llm",
        version="3",
        rules=(),
        issued_at=_ISSUED_AT,
    )


def _identity(bundle: ImmutableRuntimePolicyBundle) -> tuple[str, str, str]:
    return (bundle.bundle_id, bundle.version, bundle.canonical_digest)


def _stamp(decision: PolicyDecision) -> tuple[str, str, str]:
    return (decision.policy_bundle_id, decision.policy_bundle_version, decision.policy_bundle_digest)


_AGENT_STEP = PreModelPolicyContext(phase=PreModelPhase.AGENT_STEP, model_id="m1", denied_model_ids=("m1",))
_PLANNING = PreModelPolicyContext(
    phase=PreModelPhase.NEXUS_PLANNING,
    planner_model_id="p1",
    denied_planner_model_ids=("p1",),
)

_CASES = [
    ("pre_llm_default_allow", {}),
    ("pre_model_tenant_missing", {"tenant_id": " "}),
    ("pre_model_principal_missing", {"principal_id": ""}),
    ("pre_model_agent_id_empty", {"agent_id": " "}),
    ("pre_model_agent_step_agent_missing", {"context": PreModelPolicyContext(phase=PreModelPhase.AGENT_STEP)}),
    ("pre_llm_empty_context", {"message_count": 0}),
    ("planner_model_denied", {"context": _PLANNING}),
    ("agent_model_denied", {"agent_id": "a1", "context": _AGENT_STEP}),
]


def _evaluate(engine: RuntimePolicyEngine, overrides: dict[str, object]) -> PolicyDecision:
    arguments: dict[str, object] = {"tenant_id": "t1", "principal_id": "u1", "message_count": 1}
    arguments.update(overrides)
    return engine.evaluate_pre_llm(**arguments)  # type: ignore[arg-type]


@pytest.mark.parametrize(("reason", "overrides"), _CASES)
def test_bound_engine_stamps_every_pre_llm_decision(reason: str, overrides: dict[str, object]) -> None:
    bundle = _bundle()
    bound = _evaluate(RuntimePolicyEngine(admitted_policy_bundle=bundle), overrides)
    unbound = _evaluate(RuntimePolicyEngine(), overrides)
    assert bound.reason == reason
    assert _stamp(bound) == _identity(bundle)
    assert (bound.action, bound.reason, bound.policy_rule_id) == (
        unbound.action,
        unbound.reason,
        unbound.policy_rule_id,
    )


@pytest.mark.parametrize(("reason", "overrides"), _CASES)
def test_unbound_engine_stamps_nothing(reason: str, overrides: dict[str, object]) -> None:
    decision = _evaluate(RuntimePolicyEngine(), overrides)
    assert decision.reason == reason
    assert _stamp(decision) == ("", "", "")


def test_empty_digest_is_computed_at_admission() -> None:
    bundle = _bundle()
    engine = RuntimePolicyEngine(admitted_policy_bundle=bundle.model_copy(update={"canonical_digest": ""}))
    assert _stamp(_evaluate(engine, {})) == _identity(bundle)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"canonical_digest": "sha256:" + "0" * 64}, "bundle_canonical_digest_mismatch"),
        ({"bundle_id": " ", "canonical_digest": ""}, "bundle_id"),
        ({"version": "", "canonical_digest": ""}, "version"),
    ],
)
def test_invalid_bundle_is_rejected_at_construction(update: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RuntimePolicyEngine(admitted_policy_bundle=_bundle().model_copy(update=update))


class _CapturingEvidencePersistence:
    def __init__(self) -> None:
        self.events: list[object] = []

    def append(self, event: object, *, tenant_id: str) -> None:
        del tenant_id
        self.events.append(event)


@pytest.mark.asyncio
async def test_persisted_planning_fact_from_bound_spec_is_reconstructable() -> None:
    bundle = _bundle()
    capture = _CapturingEvidencePersistence()
    registry = AgentRegistry()
    registry.register(NexusBasicHitlTestAgent())
    spec = HostOrchestrationLoopInitSpec(
        production_mode=False,
        governance_evidence_recorder=GovernanceEvidenceRecorder(
            RuntimeEventGovernanceEvidencePersistence(capture),  # type: ignore[arg-type]
        ),
        runtime_policy_bundle=bundle,
    )
    loop = materialize_host_orchestration_backend(registry, spec)._backend  # noqa: SLF001
    task_id = mint_task_id()
    run_id = mint_run_id()
    await run_lab_nexus_task(
        loop,
        Task(
            tenant_id="t1",
            user_id="u1",
            message="plan this",
            context=TaskContext(capability="hitl.basic"),
            task_id=task_id,
        ),
        run_id=run_id,
    )
    pre_model = [
        event
        for event in capture.events
        if event.payload.get("evaluation_point", "").lower() == "pre_model"  # type: ignore[attr-defined]
    ]
    assert pre_model
    projected = project_policy_decision_provenance(
        tuple(SimpleNamespace(event=event) for event in pre_model),  # type: ignore[arg-type]
        tenant_id="t1",
        task_id=task_id,
        run_id=run_id,
    )
    assert projected
    assert {(row.policy_bundle_id, row.policy_bundle_version, row.policy_bundle_digest) for row in projected} == {
        _identity(bundle)
    }


def _planning_decision(spec: HostOrchestrationLoopInitSpec) -> PolicyDecision:
    loop = materialize_host_orchestration_backend(AgentRegistry(), spec)._backend  # noqa: SLF001
    return loop.policy_engine.evaluate_pre_llm(tenant_id="t1", principal_id="u1", message_count=1)


def test_environment_builder_hands_the_bundle_to_the_nexus_engine() -> None:
    bundle = _bundle()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="igx119b")
    bound = build_host_orchestration_loop_init_spec_from_environment(
        AgentRegistry(),
        env=env,
        runtime_policy_bundle=bundle,
    )
    unbound = build_host_orchestration_loop_init_spec_from_environment(AgentRegistry(), env=env)
    assert bound.runtime_policy_bundle is bundle
    assert unbound.runtime_policy_bundle is None
    assert _stamp(_planning_decision(bound)) == _identity(bundle)
    assert _stamp(_planning_decision(unbound)) == ("", "", "")


def test_harness_host_builder_forwards_the_bundle() -> None:
    parameter = inspect.signature(build_harness_host_runtime).parameters["runtime_policy_bundle"]
    assert parameter.default is None
    tree = ast.parse(Path(inspect.getfile(build_harness_host_runtime)).read_text(encoding="utf-8"))
    forwarded = [
        keyword.value.id
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "build_host_orchestration_loop_init_spec_from_environment"
        for keyword in call.keywords
        if keyword.arg == "runtime_policy_bundle" and isinstance(keyword.value, ast.Name)
    ]
    assert forwarded == ["runtime_policy_bundle"]


def test_nexus_loop_rejects_an_injected_engine_together_with_a_bundle() -> None:
    with pytest.raises(ValueError, match="policy_engine or runtime_policy_bundle"):
        NexusLoop(
            AgentRegistry(),
            production_mode=False,
            policy_engine=PolicyEngine(),
            runtime_policy_bundle=_bundle(),
        )
