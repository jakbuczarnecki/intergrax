# © Artur Czarnecki. All rights reserved.

"""T-IGX-102-A: fail-closed Tier-1 production GovernanceService composition."""

from __future__ import annotations

import ast
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.execution_event_position import ExecutionEventPosition
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    mint_run_id,
    mint_task_id,
    peek_active_execution_task_id,
    reset_active_execution_identity,
)
from intergrax.contracts.positioned_runtime_event import PositionedRuntimeEvent
from intergrax.contracts.runtime_policy_bundle import (
    ImmutableRuntimePolicyBundle,
    build_immutable_runtime_policy_bundle,
)
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
    reset_active_execution_governance_identity,
)
from intergrax.runtime.governance.execution_guard import GovernanceEvaluation
from intergrax.runtime.governance.governance_evidence_composition import (
    build_governance_evidence_recorder,
    build_runtime_event_governance_evidence_persistence,
)
from intergrax.runtime.governance.governance_policy_decision_evidence_recording import (
    runtime_policy_decision_from_post_run_evaluation,
)
from intergrax.runtime.governance.post_run_governance_bridge import (
    invoke_post_run_governance,
)
from intergrax.runtime.governance.production_governance_composition import (
    BundleAttestedGovernanceEvaluation,
    BundleBoundGovernanceService,
    ProductionGovernanceCompositionError,
    ProductionGovernanceInputs,
    compose_production_governance_service,
)
from intergrax.runtime.governance.service import GovernanceService
from intergrax.runtime.observability.reconstruction.policy_provenance_projection import (
    project_policy_decision_provenance,
)
from intergrax.runtime.replay.metrics import ExecutionMetrics
from intergrax.runtime.replay.models import ReconstructedRun
from intergrax.runtime.replay.policy import PolicyDecision as ReplayPolicyDecision
from intergrax.runtime.replay.policy import PolicyDecisionType
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.regression import RegressionSignals

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[4]
_MODULE = _REPO / "intergrax" / "runtime" / "governance" / "production_governance_composition.py"


class _Replay:
    def inspect_run(self, tenant_id: str, run_id: str) -> ReconstructedRun:
        _ = tenant_id
        return ReconstructedRun(
            run_id=run_id,
            steps=[],
            artifacts=[],
            tool_calls=[],
            llm_calls=[],
            final_answer=None,
        )


class _MetricsEngine:
    def compute(self, reconstructed: ReconstructedRun) -> ExecutionMetrics:
        _ = reconstructed
        return ExecutionMetrics(
            step_count=0,
            total_llm_calls=0,
            total_tool_calls=0,
            total_artifacts=0,
            total_tokens=0,
            duration=None,
            tool_steps_ratio=0.0,
            llm_steps_ratio=0.0,
        )


class _History:
    def evaluate(
        self,
        current: ExecutionMetrics,
        previous_runs: list[ExecutionMetrics],
    ) -> RegressionSignals:
        _ = current, previous_runs
        return RegressionSignals()


class _Store:
    def __init__(self) -> None:
        self.saved: list[object] = []

    def get_recent(self, agent_id: str, limit: int) -> list[object]:
        _ = agent_id, limit
        return []

    def save(self, record: object) -> None:
        self.saved.append(record)


class _Action:
    def __init__(self) -> None:
        self.handled: list[str] = []

    def handle(self, run_id: str, decision: ReplayPolicyDecision) -> None:
        _ = decision
        self.handled.append(run_id)


def _bundle() -> ImmutableRuntimePolicyBundle:
    return build_immutable_runtime_policy_bundle(
        bundle_id="bundle-102a",
        version="2026.12.1",
        rules=[],
        issued_at=datetime(2026, 12, 4, 8, 0, tzinfo=UTC),
    )


def _inputs(**overrides: object) -> ProductionGovernanceInputs:
    base = ProductionGovernanceInputs(
        policy_bundle=_bundle(),
        replay_service=_Replay(),  # type: ignore[arg-type]
        metrics_engine=_MetricsEngine(),  # type: ignore[arg-type]
        history_evaluator=_History(),  # type: ignore[arg-type]
        replay_policy_config=ExecutionPolicyConfig(),
        metrics_store=_Store(),  # type: ignore[arg-type]
        actions=(_Action(),),  # type: ignore[arg-type]
        history_window=5,
    )
    return replace(base, **overrides) if overrides else base


def test_compose_returns_bound_governance_service() -> None:
    inputs = _inputs()
    service = compose_production_governance_service(inputs)
    assert isinstance(service, GovernanceService)
    assert isinstance(service, BundleBoundGovernanceService)
    assert service.policy_bundle == inputs.policy_bundle


def test_evaluate_returns_attested_evaluation_with_unchanged_bundle() -> None:
    inputs = _inputs()
    service = compose_production_governance_service(inputs)
    evaluation = service.evaluate("tenant-1", "run-1", "agent-1")
    assert isinstance(evaluation, GovernanceEvaluation)
    assert isinstance(evaluation, BundleAttestedGovernanceEvaluation)
    bundle = inputs.policy_bundle
    assert evaluation.policy_bundle.bundle_id == bundle.bundle_id == "bundle-102a"
    assert evaluation.policy_bundle.version == bundle.version == "2026.12.1"
    assert evaluation.policy_bundle.canonical_digest == bundle.canonical_digest
    assert evaluation.policy_bundle.canonical_digest.startswith("sha256:")
    # guard side effects are preserved (metrics persisted after enforcement)
    assert len(inputs.metrics_store.saved) == 1  # type: ignore[attr-defined]


def test_empty_digest_is_recomputed_never_invented() -> None:
    bundle = _bundle().model_copy(update={"canonical_digest": ""})
    service = compose_production_governance_service(_inputs(policy_bundle=bundle))
    assert service.policy_bundle.canonical_digest == bundle.compute_digest()


def test_explicit_empty_actions_sequence_is_allowed() -> None:
    service = compose_production_governance_service(_inputs(actions=()))
    evaluation = service.evaluate("tenant-1", "run-1", "agent-1")
    assert isinstance(evaluation, BundleAttestedGovernanceEvaluation)


def test_post_run_recorder_persists_bundle_provenance_and_projection_accepts() -> None:
    inputs = _inputs()
    service = compose_production_governance_service(inputs)
    captured: list[object] = []

    class _Port:
        def append(self, event: object, *, tenant_id: str) -> PositionedRuntimeEvent:
            captured.append(event)
            return PositionedRuntimeEvent(
                event=event,  # type: ignore[arg-type]
                position=ExecutionEventPosition(len(captured)),
            )

    recorder = build_governance_evidence_recorder(
        persistence=build_runtime_event_governance_evidence_persistence(
            evidence_persistence=_Port(),  # type: ignore[arg-type]
        )
    )
    run_id = mint_run_id()
    token = bind_active_execution_identity(
        run_id=run_id,
        attempt_id=mint_attempt_id(),
        execution_id=mint_execution_id(),
        task_id=mint_task_id(),
    )
    try:
        task_id = peek_active_execution_task_id()
        assert task_id is not None
        gov_token = bind_active_execution_governance_identity(
            ActiveExecutionGovernanceIdentity(
                tenant_id="tenant-1",
                workspace_id="workspace-1",
                principal_id="principal-1",
            )
        )
        try:
            invoke_post_run_governance(
                service,
                tenant_id="tenant-1",
                run_id=str(run_id),
                agent_id="agent-1",
                governance_evidence_recorder=recorder,
            )
        finally:
            reset_active_execution_governance_identity(gov_token)
    finally:
        reset_active_execution_identity(token)

    assert len(captured) == 1
    payload = dict(captured[0].payload)  # type: ignore[attr-defined]
    bundle = inputs.policy_bundle
    assert payload["policy_bundle_id"] == bundle.bundle_id
    assert payload["policy_bundle_version"] == bundle.version
    assert payload["policy_bundle_digest"] == bundle.canonical_digest
    projected = project_policy_decision_provenance(
        tuple(
            PositionedRuntimeEvent(event=e, position=ExecutionEventPosition(i + 1))  # type: ignore[arg-type]
            for i, e in enumerate(captured)
        ),
        tenant_id="tenant-1",
        task_id=task_id,
        run_id=run_id,
    )
    assert len(projected) == 1
    assert projected[0].policy_bundle_id == bundle.bundle_id
    assert projected[0].policy_bundle_digest == bundle.canonical_digest


def test_plain_evaluation_yields_decision_without_bundle_provenance() -> None:
    plain = GovernanceEvaluation(
        decision=ReplayPolicyDecision(PolicyDecisionType.ALLOW, []),
        metrics=_MetricsEngine().compute(_Replay().inspect_run("t", "r")),
        regression=RegressionSignals(),
    )
    decision = runtime_policy_decision_from_post_run_evaluation(plain)
    assert decision.policy_bundle_id is None or decision.policy_bundle_id == ""
    assert not decision.policy_bundle_version
    assert not decision.policy_bundle_digest


def test_attested_evaluation_stamps_exactly_the_admitted_bundle() -> None:
    bundle = _bundle()
    plain = GovernanceEvaluation(
        decision=ReplayPolicyDecision(PolicyDecisionType.ALLOW, []),
        metrics=_MetricsEngine().compute(_Replay().inspect_run("t", "r")),
        regression=RegressionSignals(),
    )
    attested = BundleAttestedGovernanceEvaluation(
        decision=plain.decision,
        metrics=plain.metrics,
        regression=plain.regression,
        policy_bundle=bundle,
    )
    decision = runtime_policy_decision_from_post_run_evaluation(attested)
    assert decision.policy_bundle_id == bundle.bundle_id
    assert decision.policy_bundle_version == bundle.version
    assert decision.policy_bundle_digest == bundle.canonical_digest


def test_missing_bundle_rejected() -> None:
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(policy_bundle=None))


def test_non_bundle_object_rejected() -> None:
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(policy_bundle=object()))


def test_none_inputs_rejected() -> None:
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["bundle_id", "version"])
@pytest.mark.parametrize("value", ["", "   "])
def test_bundle_with_empty_id_or_version_rejected(field: str, value: str) -> None:
    broken = ImmutableRuntimePolicyBundle.model_construct(**{**_bundle().model_dump(), field: value})
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(policy_bundle=broken))


def test_bundle_with_mismatching_digest_rejected() -> None:
    tampered = _bundle().model_copy(update={"canonical_digest": "sha256:" + "0" * 64})
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(policy_bundle=tampered))


@pytest.mark.parametrize(
    "field",
    [
        "replay_service",
        "metrics_engine",
        "history_evaluator",
        "replay_policy_config",
        "metrics_store",
        "actions",
    ],
)
def test_missing_component_rejected(field: str) -> None:
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(**{field: None}))


@pytest.mark.parametrize(
    "overrides",
    [
        {"replay_service": object()},
        {"metrics_engine": object()},
        {"history_evaluator": object()},
        {"metrics_store": object()},
        {"replay_policy_config": object()},
        {"actions": (object(),)},
        {"actions": "not-a-sequence-of-handlers"},
    ],
)
def test_incompatible_components_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(**overrides))


@pytest.mark.parametrize("window", [0, -1, True, 1.5, None])
def test_history_window_must_be_positive_int(window: object) -> None:
    with pytest.raises(ProductionGovernanceCompositionError):
        compose_production_governance_service(_inputs(history_window=window))


def test_composition_error_is_value_error() -> None:
    assert issubclass(ProductionGovernanceCompositionError, ValueError)


def test_module_imports_no_agents_applications_or_lab_wiring() -> None:
    tree = ast.parse(_MODULE.read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for name in imported:
        root = name.split(".")[0]
        assert root not in {"agents", "applications"}, name
        assert not name.startswith("intergrax.applications"), name
        assert not name.startswith("intergrax.agents"), name
        assert name != "intergrax.runtime.wiring.harness_governance", name
