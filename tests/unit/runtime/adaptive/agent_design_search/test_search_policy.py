# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_budget_ledger_port import (
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetReservationGrant,
)
from intergrax.contracts.execution_identity import ExecutionId
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentDesignObjective,
    AggregateResourceLimits,
    BaselineConfigurationRef,
)
from intergrax.runtime.adaptive.agent_design_search.search_policy import (
    AgentDesignSearchPolicy,
    SearchAdmissionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import merge_strategy_configuration_digest
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore


class AdasLabBudgetLedger:
    """Minimal ledger for ADAS LAB qualification — admits and records consumption."""

    def snapshot_root_available(self) -> RunBudget:
        return RunBudget(max_total_tokens=1_000_000)

    def grant_child_budget(
        self,
        *,
        execution_id: ExecutionId,
        parent_execution_id: ExecutionId,
        decision: ChildBudgetAllocationDecision,
    ) -> ExecutionBudgetReservationGrant:
        _ = decision
        return ExecutionBudgetReservationGrant(
            execution_id=execution_id,
            parent_execution_id=parent_execution_id,
            mode=ExecutionBudgetAllocationMode.SHARED,
            reservation_allowance=None,
        )

    def release_child_budget(self, execution_id: ExecutionId) -> None:
        _ = execution_id

    def ensure_shared_participant(
        self,
        execution_id: ExecutionId,
        *,
        parent_execution_id: ExecutionId,
    ) -> None:
        _ = (execution_id, parent_execution_id)

    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        _ = (execution_id, amounts)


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


def test_budget_exhaustion_blocks_second_root() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    assert policy.admit_root_execution(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    assert policy.admit_root_execution(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_f123456789abcdef0123456789abcdef",
    )
    outcome, _ = policy.admit_root_execution(search_run_id="run-1", candidate_id="cand-1")
    assert outcome is SearchAdmissionOutcome.REJECTED_BUDGET


def test_cancellation_blocks_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    policy.request_cancel()
    outcome, _ = policy.admit_root_execution(search_run_id="run-1")
    assert outcome is SearchAdmissionOutcome.REJECTED_CANCELLED


def test_missing_accounting_blocks_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=None,
        monetary=None,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    outcome, _ = policy.admit_root_execution(search_run_id="run-1")
    assert outcome is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING


def test_deadline_exceeded() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now - timedelta(minutes=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    outcome, _ = policy.admit_root_execution(search_run_id="run-1", now=now)
    assert outcome is SearchAdmissionOutcome.REJECTED_DEADLINE


def test_admitted_run_budget_derived_from_aggregate_and_ledger() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    outcome, _ = policy.admit_root_execution(search_run_id="run-1")
    assert outcome is SearchAdmissionOutcome.ADMITTED
    assert policy.admitted_run_budget.max_total_tokens == 10_000


def test_admitted_run_budget_caps_to_remaining_aggregate() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    assert policy.admit_root_execution(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=9_500.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    outcome, _ = policy.admit_root_execution(search_run_id="run-1", candidate_id="cand")
    assert outcome is SearchAdmissionOutcome.ADMITTED
    assert policy.admitted_run_budget.max_total_tokens == 500
