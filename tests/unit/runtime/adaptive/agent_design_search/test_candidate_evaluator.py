# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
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
        dataset_id="ds-1",
        dataset_content_digest="b" * 64,
        acceptance_criteria_ref="crit-1",
        aggregate_limits=limits,
        created_by="operator",
        created_at=now,
        min_utility_delta=0.01,
    )


def test_select_candidate_when_improvement() -> None:
    ev = AgentCandidateEvaluator()
    baseline = ev.build_eval_result(
        candidate_id="cand-1",
        execution_id="exec_base",
        final_response="ADAS_MARKER_B",
        baseline=True,
    )
    candidate = ev.build_eval_result(
        candidate_id="cand-1",
        execution_id="exec_cand",
        final_response="ADAS_MARKER_A ADAS_MARKER_B",
        baseline=False,
        baseline_execution_id="exec_base",
    )
    store = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(store))
    sel = ev.select(objective=objective, baseline=baseline, candidate=candidate)
    assert sel.outcome is SearchSelectionOutcome.SELECT_CANDIDATE


def test_abstain_when_both_fail() -> None:
    ev = AgentCandidateEvaluator()
    baseline = ev.build_eval_result(
        candidate_id="cand-1",
        execution_id="exec_base",
        final_response="",
        baseline=True,
    )
    candidate = ev.build_eval_result(
        candidate_id="cand-1",
        execution_id="exec_cand",
        final_response="",
        baseline=False,
    )
    store = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(store))
    sel = ev.select(objective=objective, baseline=baseline, candidate=candidate)
    assert sel.outcome is SearchSelectionOutcome.ABSTAIN


def test_retain_baseline_without_improvement() -> None:
    ev = AgentCandidateEvaluator()
    baseline = ev.build_eval_result(
        candidate_id="cand-1",
        execution_id="exec_base",
        final_response="ADAS_MARKER_A ADAS_MARKER_B",
        baseline=True,
    )
    candidate = ev.build_eval_result(
        candidate_id="cand-1",
        execution_id="exec_cand",
        final_response="ADAS_MARKER_B",
        baseline=False,
    )
    store = InMemoryProfileVersionStore()
    objective = sample_w1_objective(baseline=seed_baseline_profile(store))
    sel = ev.select(objective=objective, baseline=baseline, candidate=candidate)
    assert sel.outcome is SearchSelectionOutcome.RETAIN_BASELINE
