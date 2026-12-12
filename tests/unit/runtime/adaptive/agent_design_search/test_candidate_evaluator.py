# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
    ComparativeSelection,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentDesignObjective,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import merge_strategy_configuration_digest
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_DATASET,
    LAB_DATASET_DIGEST,
    SilentOnSecondScenarioEvaluator,
    lab_evaluator,
)


def _envelope(tenant_id: str = "tenant-a", workspace_id: str = "ws-a") -> AdasOperationalEnvelope:
    now = datetime.now(UTC)
    return AdasOperationalEnvelope.model_validate(
        {
            "created_at": now,
            "created_by": "operator",
            "tenant_id": tenant_id,
            "workspace_id": workspace_id,
            "accepted_scope_ref": "scope/lab",
            "retention_policy": "lab-default",
            "correlation_id": "corr-1",
            "trace_id": "trace-1",
            "policy_context_id": "policy-1",
        }
    )


def seed_baseline_profile(
    store: InMemoryProfileVersionStore,
    *,
    merge: MergeStrategy = MergeStrategy.LAST_WINS,
    tenant_id: str = "tenant-a",
    version_id: str = "baseline-v1",
) -> BaselineConfigurationRef:
    store.create_from_draft(
        ProfileVersionDraft(
            version_id=version_id,
            artifact_type=ProfileArtifactType.ORCHESTRATION,
            artifact_payload={"merge_strategy": merge.value},
            status=ProfileVersionStatus.ACTIVE,
            created_by="operator",
        ),
        tenant_id=tenant_id,
        task_class="merge-lab",
    )
    digest = merge_strategy_configuration_digest(merge)
    return BaselineConfigurationRef(
        baseline_version_id=version_id,
        baseline_configuration_digest=digest,
        artifact_type=ProfileArtifactType.ORCHESTRATION,
    )


def sample_w1_objective(
    *,
    baseline: BaselineConfigurationRef,
    tenant_id: str = "tenant-a",
    workspace_id: str = "ws-a",
    limits: AggregateResourceLimits | None = None,
) -> AgentDesignObjective:
    now = datetime.now(UTC)
    if limits is None:
        limits = AggregateResourceLimits(
            aggregate_token_allowance=10_000.0,
            aggregate_monetary_allowance=100.0,
            deadline_at=now + timedelta(hours=1),
        )
    return AgentDesignObjective(
        objective_id="obj-w1-lab",
        tenant_id=tenant_id,
        workspace_id=workspace_id,
        task_class="merge-lab",
        target_capability="orchestration.profile",
        envelope=_envelope(tenant_id, workspace_id),
        baseline=baseline,
        goal_summary="W1 merge_strategy LAB",
        success_metric="utility",
        dataset_id=LAB_DATASET.dataset_id,
        dataset_content_digest=LAB_DATASET_DIGEST,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=limits,
        created_by="operator",
        created_at=now,
        min_utility_delta=0.01,
    )


def _select(
    baseline_response: str,
    candidate_response: str,
    evaluator: AgentCandidateEvaluator | None = None,
    candidate_tokens: float | None = 2.0,
) -> ComparativeSelection:
    ev = evaluator or lab_evaluator()
    evaluation = ev.evaluate(
        tenant_id="tenant-a",
        candidate_id="cand-1",
        baseline=AdasArmOutput(
            execution_id="exec_base",
            final_response=baseline_response,
            configuration_digest=merge_strategy_configuration_digest(MergeStrategy.LAST_WINS),
            tokens_consumed=1.0,
        ),
        candidate=AdasArmOutput(
            execution_id="exec_cand",
            final_response=candidate_response,
            configuration_digest=merge_strategy_configuration_digest(MergeStrategy.CONCAT),
            tokens_consumed=candidate_tokens,
        ),
    )
    store = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(store))
    return ev.select(objective=objective, evaluation=evaluation)


def test_select_candidate_when_improvement() -> None:
    sel = _select("ADAS_MARKER_B", "ADAS_MARKER_A ADAS_MARKER_B")
    assert sel.outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert sel.candidate_result.total_tokens == 2
    assert sel.candidate_result.latency_ms is None


def test_unmeasured_tokens_stay_unknown_and_prevent_selection() -> None:
    sel = _select("ADAS_MARKER_B", "ADAS_MARKER_A ADAS_MARKER_B", candidate_tokens=None)
    assert sel.outcome is SearchSelectionOutcome.ABSTAIN
    assert sel.candidate_result.total_tokens is None
    assert sel.candidate_result.latency_ms is None
    assert sel.candidate_result.evidence_complete is False


def test_abstain_when_both_fail() -> None:
    sel = _select("", "")
    assert sel.outcome is SearchSelectionOutcome.ABSTAIN


def test_retain_baseline_without_improvement() -> None:
    sel = _select("ADAS_MARKER_A ADAS_MARKER_B", "ADAS_MARKER_B")
    assert sel.outcome is SearchSelectionOutcome.RETAIN_BASELINE


def test_missing_mandatory_evaluation_evidence_prevents_selection() -> None:
    sel = _select(
        "ADAS_MARKER_B",
        "ADAS_MARKER_A ADAS_MARKER_B",
        lab_evaluator(rule=SilentOnSecondScenarioEvaluator()),
    )
    assert sel.outcome is SearchSelectionOutcome.ABSTAIN
    assert sel.candidate_result.passed is False
    assert sel.candidate_result.evidence_complete is False
    assert sel.candidate_result.quality_score is None
