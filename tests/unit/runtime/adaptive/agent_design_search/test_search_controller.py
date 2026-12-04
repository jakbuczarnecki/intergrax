# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.agent_execution_result import AgentExecutionResult, AgentExecutionStatus
from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_budget_ledger_port import (
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetReservationGrant,
)
from intergrax.contracts.execution_identity import ExecutionId, mint_execution_id
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import AgentCandidateEvaluator
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentDesignObjective,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ResourceAccountingEvidence,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import AgentDesignSearchController
from intergrax.runtime.adaptive.agent_design_search.search_policy import AgentDesignSearchPolicy
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    merge_strategy_configuration_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.nexus.response.final_response_composer import FinalResponseComposer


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


class FinalResponseLabRootPort:
    """Canonical composition path via FinalResponseComposer (Â§5.30)."""

    def __init__(
        self,
        *,
        empty_response: bool = False,
        force_mismatch: bool = False,
    ) -> None:
        self._empty = empty_response
        self._force_mismatch = force_mismatch
        self.execution_ids: list[str] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        if self._empty:
            return AdasRootExecutionOutcome(
                execution_id=mint_execution_id(),
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                tokens_consumed=1.0,
                monetary_consumed=0.0,
                succeeded=True,
            )
        run_id = "run_0123456789abcdef0123456789abcdef"
        results = [
            AgentExecutionResult(
                agent_id="adas_lab_agent_a",
                run_id=run_id,
                status=AgentExecutionStatus.COMPLETED,
                summary="ADAS_MARKER_A",
            ),
            AgentExecutionResult(
                agent_id="adas_lab_agent_b",
                run_id=run_id,
                status=AgentExecutionStatus.COMPLETED,
                summary="ADAS_MARKER_B",
            ),
        ]
        composer = FinalResponseComposer(merge_strategy=request.merge_strategy)
        final = composer.compose_summary(results)
        execution_id = mint_execution_id()
        self.execution_ids.append(execution_id)
        effective = MergeStrategy.CONCAT if self._force_mismatch else request.merge_strategy
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response=final,
            effective_merge_strategy=effective,
            tokens_consumed=10.0,
            monetary_consumed=0.01,
            succeeded=True,
        )


class FailingConsumeLedger(AdasLabBudgetLedger):
    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        raise RuntimeError("ledger consume failed")


class PartialTelemetryLabRootPort(FinalResponseLabRootPort):
    """Override baseline telemetry to induce partial accounting on the first root."""

    def __init__(
        self,
        *,
        baseline_tokens: float | None = 1.0,
        baseline_monetary: float | None = 0.0,
    ) -> None:
        super().__init__()
        self._baseline_tokens = baseline_tokens
        self._baseline_monetary = baseline_monetary

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        if request.label == "baseline" and outcome.succeeded:
            return AdasRootExecutionOutcome(
                execution_id=outcome.execution_id,
                final_response=outcome.final_response,
                effective_merge_strategy=outcome.effective_merge_strategy,
                tokens_consumed=self._baseline_tokens,
                monetary_consumed=self._baseline_monetary,
                succeeded=True,
            )
        return outcome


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


def _controller(port: FinalResponseLabRootPort) -> tuple[AgentDesignSearchController, InMemoryAgentDesignArchive]:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    archive = InMemoryAgentDesignArchive()
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    controller = AgentDesignSearchController(
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=AgentCandidateEvaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
    )
    return controller, archive


@pytest.mark.asyncio
async def test_controller_positive_w1_loop() -> None:
    port = FinalResponseLabRootPort()
    controller, archive = _controller(port)
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    result = await controller.run(objective)
    assert result.status == "completed"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert len(port.execution_ids) == 2
    assert port.execution_ids[0] != port.execution_ids[1]
    assert result.baseline_execution_ref is not None
    assert result.candidate_execution_ref is not None
    assert result.resource_accounting.root_executions_consumed == 2


class AppendRecordingArchive(InMemoryAgentDesignArchive):
    """Record archive appends without changing archive behaviour."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshot_appends: list[AgentCandidateRecord] = []
        self.sealed_appends: list[AgentCandidateEvidenceBundle] = []

    def append_candidate_snapshot(
        self,
        record: AgentCandidateRecord,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateRecord:
        self.snapshot_appends.append(record)
        return super().append_candidate_snapshot(record, tenant_id=tenant_id, workspace_id=workspace_id)

    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle:
        self.sealed_appends.append(bundle)
        return super().append_sealed_evidence_bundle(bundle, tenant_id=tenant_id, workspace_id=workspace_id)


def _search_controller(
    store: InMemoryProfileVersionStore,
    port: FinalResponseLabRootPort,
    policy: AgentDesignSearchPolicy,
    archive: InMemoryAgentDesignArchive,
) -> AgentDesignSearchController:
    return AgentDesignSearchController(
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=AgentCandidateEvaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
    )


@pytest.mark.parametrize(
    ("port", "ledger", "expected_tokens", "expected_monetary"),
    [
        pytest.param(
            PartialTelemetryLabRootPort(baseline_tokens=None, baseline_monetary=0.0),
            AdasLabBudgetLedger(),
            None,
            0.0,
            id="partial-tokens",
        ),
        pytest.param(
            PartialTelemetryLabRootPort(baseline_tokens=1.0, baseline_monetary=None),
            AdasLabBudgetLedger(),
            1.0,
            None,
            id="partial-monetary",
        ),
        pytest.param(
            FinalResponseLabRootPort(),
            FailingConsumeLedger(),
            10.0,
            0.01,
            id="ledger-failure",
        ),
    ],
)
@pytest.mark.asyncio
async def test_incomplete_baseline_accounting_blocks_candidate(
    port,
    ledger,
    expected_tokens,
    expected_monetary,
) -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)

    cancelled_port = FinalResponseLabRootPort()
    cancelled_policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    cancelled_policy.request_cancel()
    cancelled_controller = _search_controller(store, cancelled_port, cancelled_policy, InMemoryAgentDesignArchive())
    cancelled = await cancelled_controller.run(objective)
    assert cancelled.status == "cancelled"
    assert cancelled.structured_stop_reason is not None
    assert cancelled.structured_stop_reason.reason_code == "cancelled"
    assert cancelled_port.execution_ids == []
    assert cancelled_policy.root_executions_consumed == 0

    archive = AppendRecordingArchive()
    policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger)
    result = await _search_controller(store, port, policy, archive).run(objective)
    assert len(port.execution_ids) == 1
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "accounting_incomplete"
    assert "baseline" in result.structured_stop_reason.detail
    assert result.baseline_execution_ref == port.execution_ids[0]
    assert result.candidate_execution_ref is None
    assert result.generated_candidate_ids == ()
    assert result.resource_accounting == ResourceAccountingEvidence(
        tokens_consumed=expected_tokens,
        monetary_consumed=expected_monetary,
        root_executions_consumed=1,
    )
    assert policy.accounting_reconciled is False
    assert archive.snapshot_appends == []
    assert archive.sealed_appends == []
