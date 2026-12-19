# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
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
    ResourceAccountingEvidence,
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


class ConsumeTrackingLedger(AdasLabBudgetLedger):
    def __init__(self) -> None:
        super().__init__()
        self.consumed: list[BudgetUsageTotals] = []

    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        self.consumed.append(amounts)


class FailingConsumeLedger(AdasLabBudgetLedger):
    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        raise RuntimeError("ledger consume failed")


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
    assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_f123456789abcdef0123456789abcdef",
    )
    outcome, _ = policy.admit_search_root(search_run_id="run-1", candidate_id="cand-1")
    assert outcome is SearchAdmissionOutcome.REJECTED_BUDGET


def test_cancellation_blocks_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    policy.request_cancel()
    outcome, _ = policy.admit_search_root(search_run_id="run-1")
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
    outcome, _ = policy.admit_search_root(search_run_id="run-1")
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
    outcome, _ = policy.admit_search_root(search_run_id="run-1", now=now)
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
    outcome, _ = policy.admit_search_root(search_run_id="run-1")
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
    assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=9_500.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    outcome, _ = policy.admit_search_root(search_run_id="run-1", candidate_id="cand")
    assert outcome is SearchAdmissionOutcome.ADMITTED
    assert policy.admitted_run_budget.max_total_tokens == 500


@pytest.mark.parametrize(
    ("tokens", "monetary", "missing_field"),
    [
        (None, 0.0, "tokens"),
        (1.0, None, "monetary"),
    ],
)
def test_partial_telemetry_blocks_admission(
    tokens: float | None,
    monetary: float | None,
    missing_field: str,
) -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    ledger = ConsumeTrackingLedger()
    policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger)
    assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    evidence = policy.reconcile_execution(
        tokens=tokens,
        monetary=monetary,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    assert policy.root_executions_consumed == 0
    assert not policy.accounting_reconciled
    assert ledger.consumed == []
    if missing_field == "tokens":
        assert evidence.tokens_consumed is None
        assert evidence.monetary_consumed == monetary
    else:
        assert evidence.tokens_consumed == tokens
        assert evidence.monetary_consumed is None
    blocked, _ = policy.admit_search_root(search_run_id="run-1", candidate_id="cand-1")
    assert blocked is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING


def test_ledger_reconciliation_failure_blocks_admission() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=FailingConsumeLedger())
    assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    evidence = policy.reconcile_execution(
        tokens=1.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    assert evidence.tokens_consumed == 1.0
    assert evidence.monetary_consumed == 0.0
    assert policy.root_executions_consumed == 0
    assert not policy.accounting_reconciled
    blocked, _ = policy.admit_search_root(search_run_id="run-1", candidate_id="cand-1")
    assert blocked is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING


class RecordingConsumeLedger(AdasLabBudgetLedger):
    """Record every consume attempt and optionally fail from the configured one."""

    def __init__(self, *, fail_on: int | None = None) -> None:
        super().__init__()
        self._fail_on = fail_on
        self.attempts = 0
        self.consumed: list[BudgetUsageTotals] = []

    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        self.attempts += 1
        if self._fail_on is not None and self.attempts >= self._fail_on:
            raise RuntimeError("ledger consume failed")
        self.consumed.append(amounts)


@pytest.mark.parametrize(
    ("tokens", "monetary", "fail_on", "expected_tokens", "expected_monetary", "expected_attempts"),
    [
        pytest.param(None, 0.0, None, None, 0.0, 1, id="candidate-tokens-unknown"),
        pytest.param(3.0, None, None, 13.0, None, 1, id="candidate-monetary-unknown"),
        pytest.param(3.0, 0.0, 2, 13.0, 0.0, 2, id="candidate-ledger-failure"),
    ],
)
def test_failed_second_reconciliation_preserves_aggregate_observations(
    tokens: float | None,
    monetary: float | None,
    fail_on: int | None,
    expected_tokens: float | None,
    expected_monetary: float | None,
    expected_attempts: int,
) -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    ledger = RecordingConsumeLedger(fail_on=fail_on)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger)
    assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    policy.reconcile_execution(
        tokens=10.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    admitted, _ = policy.admit_search_root(search_run_id="run-1", candidate_id="cand-1")
    assert admitted is SearchAdmissionOutcome.ADMITTED
    policy.mark_dispatched()
    evidence = policy.reconcile_execution(
        tokens=tokens,
        monetary=monetary,
        execution_id="exec_f123456789abcdef0123456789abcdef",
    )
    assert evidence == ResourceAccountingEvidence(
        tokens_consumed=expected_tokens,
        monetary_consumed=expected_monetary,
        root_executions_consumed=2,
    )
    assert policy.root_executions_consumed == 1
    assert policy.accounting_reconciled is False
    blocked, _ = policy.admit_search_root(search_run_id="run-1", candidate_id="cand-2")
    assert blocked is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING
    assert ledger.attempts == expected_attempts
    assert len(ledger.consumed) == 1


def test_third_root_admission_rejected() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    for execution_id in ("exec_0123456789abcdef0123456789abcdef", "exec_f123456789abcdef0123456789abcdef"):
        assert policy.admit_search_root(search_run_id="run-1")[0] is SearchAdmissionOutcome.ADMITTED
        policy.mark_dispatched()
        policy.reconcile_execution(tokens=1.0, monetary=0.0, execution_id=execution_id)
    outcome, stop = policy.admit_search_root(search_run_id="run-1", candidate_id="cand-1")
    assert outcome is SearchAdmissionOutcome.REJECTED_BUDGET
    assert stop is not None
    assert stop.detail == "root execution budget exhausted"


def _policy_with_allowance() -> AgentDesignSearchPolicy:
    baseline = seed_baseline_profile(InMemoryProfileVersionStore())
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=datetime.now(UTC) + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    return AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())


def test_unpriced_model_call_charge_refuses_admission_as_unknown_accounting() -> None:
    policy = _policy_with_allowance()
    policy.charge_model_call(tokens=10.0, monetary=None)

    outcome, _ = policy.admit_search_root(search_run_id="run-1")

    assert outcome is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING
    assert policy.evidence().monetary_consumed is None


def test_priced_model_call_charge_keeps_admission_open() -> None:
    policy = _policy_with_allowance()
    policy.charge_model_call(tokens=10.0, monetary=0.5)

    outcome, _ = policy.admit_search_root(search_run_id="run-1")

    assert outcome is SearchAdmissionOutcome.ADMITTED
    assert policy.evidence().monetary_consumed == 0.5
