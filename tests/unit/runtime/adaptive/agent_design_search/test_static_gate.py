# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateDraft,
    AgentDesignObjective,
    AgentDesignSearchRun,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ConfigurationDelta,
    ResourceAccountingEvidence,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    merge_strategy_configuration_digest,
)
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


def test_merge_strategy_configuration_digest_stable() -> None:
    d1 = merge_strategy_configuration_digest(MergeStrategy.LAST_WINS)
    d2 = merge_strategy_configuration_digest(MergeStrategy.LAST_WINS)
    assert d1 == d2
    assert len(d1) == 64


def test_foreign_tenant_candidate_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id=objective.objective_id,
        search_run_id="run-1",
        tenant_id="foreign",
        workspace_id=objective.workspace_id,
        lineage_id="lineage-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="x",
        baseline=baseline,
        candidate_configuration_digest=merge_strategy_configuration_digest(MergeStrategy.CONCAT),
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    decision = gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    )
    assert not decision.passed
    assert "foreign_tenant" in decision.rule_ids


def test_foreign_workspace_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id=objective.objective_id,
        search_run_id="run-1",
        tenant_id=objective.tenant_id,
        workspace_id="foreign-ws",
        lineage_id="lineage-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="x",
        baseline=baseline,
        candidate_configuration_digest=merge_strategy_configuration_digest(MergeStrategy.CONCAT),
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    decision = gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    )
    assert not decision.passed
    assert "foreign_workspace" in decision.rule_ids


def test_invalid_configuration_digest_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-1",
        objective_id=objective.objective_id,
        search_run_id="run-1",
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        lineage_id="lineage-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="x",
        baseline=baseline,
        candidate_configuration_digest="0" * 64,
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-1",
        objective_id=objective.objective_id,
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        task_class=objective.task_class,
        envelope=objective.envelope,
        strategy_name="rule_based_w1_merge",
        status="running",
        baseline=baseline,
        resource_accounting=ResourceAccountingEvidence(),
        started_at=now,
    )
    decision = gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    )
    assert not decision.passed
    assert "invalid_configuration" in decision.rule_ids


def test_baseline_binding_verified() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    gate = AgentStaticGate(store)
    objective = sample_w1_objective(baseline=baseline)
    decision = gate.validate_baseline_binding(
        baseline,
        objective=objective,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
        task_class=objective.task_class,
    )
    assert decision.passed
