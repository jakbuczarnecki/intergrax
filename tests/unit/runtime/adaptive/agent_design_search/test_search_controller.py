# Â© Artur Czarnecki. All rights reserved.

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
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
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateDraft,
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
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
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
from intergrax.utils.attribute_access import optional
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_DATASET,
    LAB_DATASET_DIGEST,
    lab_admission,
    lab_evaluator,
)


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
        dataset_id=LAB_DATASET.dataset_id,
        dataset_content_digest=LAB_DATASET_DIGEST,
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
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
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
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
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
    detail = result.structured_stop_reason.detail
    assert detail is not None
    assert "baseline" in detail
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


class HookLabRootPort(FinalResponseLabRootPort):
    """Record dispatched requests and run a test hook while the baseline arm executes."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[AdasRootExecutionRequest] = []
        self.events: list[str] = []
        self.on_baseline: Callable[[], None] | None = None

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.requests.append(request)
        self.events.append(f"start:{request.label}")
        await asyncio.sleep(0)
        outcome = await super().execute_root(request)
        if request.label == "baseline" and self.on_baseline is not None:
            self.on_baseline()
        self.events.append(f"end:{request.label}")
        return outcome


class FaultArmLabRootPort(FinalResponseLabRootPort):
    """Fail or raise on a selected arm."""

    def __init__(self, *, fail_arm: str | None = None, raise_arm: str | None = None) -> None:
        super().__init__()
        self._fail_arm = fail_arm
        self._raise_arm = raise_arm
        self.labels: list[str] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        self.labels.append(request.label)
        if request.label == self._raise_arm:
            raise RuntimeError("sensitive port message")
        outcome = await super().execute_root(request)
        if request.label == self._fail_arm:
            return replace(outcome, succeeded=False, failure_reason="arm failed")
        return outcome


class SnapshotFailsLedger(AdasLabBudgetLedger):
    """Raise on the root snapshot starting at a selected call."""

    def __init__(self, *, fail_from: int) -> None:
        self._fail_from = fail_from
        self._calls = 0

    def snapshot_root_available(self) -> RunBudget:
        self._calls += 1
        if self._calls >= self._fail_from:
            raise RuntimeError("ledger snapshot failed")
        return super().snapshot_root_available()


class NoProposalStrategy(RuleBasedVariantStrategy):
    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        _ = (objective, search_run_id, baseline, baseline_merge_strategy)
        return None


def _lab_search(
    port: FinalResponseLabRootPort,
    *,
    ledger: AdasLabBudgetLedger | None = None,
    token_allowance: float = 10_000.0,
    strategy: RuleBasedVariantStrategy | None = None,
) -> tuple[AgentDesignSearchController, AgentDesignObjective, AgentDesignSearchPolicy, AppendRecordingArchive]:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=token_allowance,
        aggregate_monetary_allowance=100.0,
        deadline_at=datetime.now(UTC) + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    archive = AppendRecordingArchive()
    policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger or AdasLabBudgetLedger())
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=strategy or RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
    )
    return controller, objective, policy, archive


def _expire_deadline(policy: AgentDesignSearchPolicy) -> None:
    objective = policy.objective
    limits = objective.aggregate_limits.model_copy(update={"deadline_at": datetime.now(UTC) - timedelta(seconds=1)})
    policy.objective = objective.model_copy(update={"aggregate_limits": limits})


@pytest.mark.asyncio
async def test_cancel_after_baseline_keeps_baseline_ref_and_accounting() -> None:
    port = HookLabRootPort()
    controller, objective, policy, archive = _lab_search(port)
    port.on_baseline = policy.request_cancel
    result = await controller.run(objective)
    assert len(port.requests) == 1
    assert result.status == "cancelled"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "cancelled"
    assert result.baseline_execution_ref == port.execution_ids[0]
    assert result.candidate_execution_ref is None
    assert result.resource_accounting == ResourceAccountingEvidence(
        tokens_consumed=10.0,
        monetary_consumed=0.01,
        root_executions_consumed=1,
    )
    assert result.generated_candidate_ids == ()
    assert archive.sealed_appends == []


@pytest.mark.parametrize(
    ("kind", "detail"),
    [
        pytest.param("deadline", "deadline exceeded", id="deadline"),
        pytest.param("budget", "aggregate budget exhausted", id="budget"),
        pytest.param("unknown_accounting", "ledger unavailable", id="unknown_ledger"),
    ],
)
@pytest.mark.asyncio
async def test_admission_rejection_keeps_truthful_evidence(kind: str, detail: str) -> None:
    port = HookLabRootPort()
    controller, objective, policy, archive = _lab_search(
        port,
        ledger=SnapshotFailsLedger(fail_from=2) if kind == "unknown_accounting" else None,
        token_allowance=10.0 if kind == "budget" else 10_000.0,
    )
    if kind == "deadline":
        port.on_baseline = lambda: _expire_deadline(policy)
    result = await controller.run(objective)
    assert len(port.requests) == 1
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == f"admission_rejected_{kind}"
    assert result.structured_stop_reason.detail == detail
    assert result.baseline_execution_ref == port.execution_ids[0]
    assert result.candidate_execution_ref is None
    assert result.resource_accounting == ResourceAccountingEvidence(
        tokens_consumed=10.0,
        monetary_consumed=0.01,
        root_executions_consumed=1,
    )
    assert len(result.generated_candidate_ids) == 1
    assert archive.sealed_appends == []


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("deadline", id="deadline"),
        pytest.param("unknown_accounting", id="unknown_ledger"),
    ],
)
@pytest.mark.asyncio
async def test_baseline_admission_rejection_is_not_cancellation(kind: str) -> None:
    port = HookLabRootPort()
    controller, objective, policy, archive = _lab_search(
        port,
        ledger=SnapshotFailsLedger(fail_from=1) if kind == "unknown_accounting" else None,
    )
    if kind == "deadline":
        _expire_deadline(policy)
    result = await controller.run(objective)
    assert port.requests == []
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == f"admission_rejected_{kind}"
    assert result.baseline_execution_ref is None
    assert result.candidate_execution_ref is None
    assert result.resource_accounting == ResourceAccountingEvidence()
    assert result.generated_candidate_ids == ()
    assert archive.sealed_appends == []


@dataclass(frozen=True)
class ArmFailureCase:
    reason: str
    labels: tuple[str, ...]
    accounting: ResourceAccountingEvidence
    baseline_ref: bool
    candidate_ref: bool
    generated: int
    fail_arm: str | None = None
    raise_arm: str | None = None
    no_proposal: bool = False


def _accounting(tokens: float | None, monetary: float | None, roots: int) -> ResourceAccountingEvidence:
    return ResourceAccountingEvidence(
        tokens_consumed=tokens,
        monetary_consumed=monetary,
        root_executions_consumed=roots,
    )


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            ArmFailureCase(
                "baseline execution failed",
                ("baseline",),
                _accounting(10.0, 0.01, 1),
                True,
                False,
                0,
                fail_arm="baseline",
            ),
            id="baseline_failed",
        ),
        pytest.param(
            ArmFailureCase(
                "candidate execution failed",
                ("baseline", "candidate"),
                _accounting(20.0, 0.02, 2),
                True,
                True,
                1,
                fail_arm="candidate",
            ),
            id="candidate_failed",
        ),
        pytest.param(
            ArmFailureCase(
                "candidate proposal failed",
                ("baseline",),
                _accounting(10.0, 0.01, 1),
                True,
                False,
                0,
                no_proposal=True,
            ),
            id="proposal_failed",
        ),
        pytest.param(
            ArmFailureCase(
                "baseline execution failed",
                ("baseline",),
                _accounting(None, None, 1),
                False,
                False,
                0,
                raise_arm="baseline",
            ),
            id="baseline_exception",
        ),
        pytest.param(
            ArmFailureCase(
                "candidate execution failed",
                ("baseline", "candidate"),
                _accounting(None, None, 2),
                True,
                False,
                1,
                raise_arm="candidate",
            ),
            id="candidate_exception",
        ),
    ],
)
@pytest.mark.asyncio
async def test_arm_failure_keeps_dispatched_evidence(case: ArmFailureCase) -> None:
    port = FaultArmLabRootPort(fail_arm=case.fail_arm, raise_arm=case.raise_arm)
    controller, objective, _, archive = _lab_search(
        port,
        strategy=NoProposalStrategy() if case.no_proposal else None,
    )
    try:
        result = await controller.run(objective)
    except RuntimeError:
        pytest.fail("execution port exception escaped run()")
    assert tuple(port.labels) == case.labels
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == case.reason
    assert result.baseline_execution_ref == (port.execution_ids[0] if case.baseline_ref else None)
    assert result.candidate_execution_ref == (port.execution_ids[1] if case.candidate_ref else None)
    assert len(result.generated_candidate_ids) == case.generated
    assert result.resource_accounting == case.accounting
    if case.raise_arm is not None:
        assert result.structured_stop_reason.detail == "RuntimeError"
    assert archive.sealed_appends == []


@pytest.mark.asyncio
async def test_ledger_failure_cause_is_kept_in_evidence() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, _, _ = _lab_search(port, ledger=FailingConsumeLedger())
    result = await controller.run(objective)
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "accounting_incomplete"
    detail = result.structured_stop_reason.detail
    assert detail is not None
    assert "baseline" in detail
    assert "RuntimeError" in detail
    assert "ledger consume failed" not in detail


@pytest.mark.asyncio
async def test_arm_requests_differ_only_in_merge_strategy() -> None:
    port = HookLabRootPort()
    controller, objective, _, _ = _lab_search(port)
    await controller.run(objective)
    baseline, candidate = port.requests
    differing = {
        item.name
        for item in fields(AdasRootExecutionRequest)
        if optional(baseline, item.name) != optional(candidate, item.name)
    }
    # The label names the arm and the admitted budget is the remaining aggregate envelope.
    assert differing == {"merge_strategy", "label", "admitted_run_budget"}
    assert (baseline.label, candidate.label) == ("baseline", "candidate")
    assert (baseline.merge_strategy, candidate.merge_strategy) == (MergeStrategy.LAST_WINS, MergeStrategy.CONCAT)
    assert baseline.admitted_run_budget.max_total_tokens == 10_000
    assert candidate.admitted_run_budget.max_total_tokens == 9_990


@pytest.mark.asyncio
async def test_roots_dispatch_sequentially_without_retry() -> None:
    port = HookLabRootPort()
    controller, objective, _, _ = _lab_search(port)
    await controller.run(objective)
    assert port.events == ["start:baseline", "end:baseline", "start:candidate", "end:candidate"]

    failing = FaultArmLabRootPort(fail_arm="baseline")
    controller, objective, _, _ = _lab_search(failing)
    await controller.run(objective)
    assert failing.labels == ["baseline"]


@pytest.mark.asyncio
async def test_token_budget_refusal_prevents_any_additional_dispatch() -> None:
    """N06 at controller level: after the token budget is refused, no further root is dispatched or selected."""
    port = HookLabRootPort()
    controller, objective, _, archive = _lab_search(port, token_allowance=10.0)
    result = await controller.run(objective)
    assert port.events == ["start:baseline", "end:baseline"]
    assert len(port.requests) == 1
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "admission_rejected_budget"
    assert result.candidate_execution_ref is None
    assert result.resource_accounting.root_executions_consumed == 1
    assert archive.sealed_appends == []


@pytest.mark.parametrize(
    ("mismatch", "reason"),
    [
        pytest.param("digest", "baseline configuration digest mismatch", id="digest"),
        pytest.param("value", "invalid baseline merge strategy", id="value"),
        pytest.param("artifact_type", "baseline artifact type mismatch", id="artifact_type"),
    ],
)
@pytest.mark.asyncio
async def test_baseline_binding_mismatch_blocks_dispatch(mismatch: str, reason: str) -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    if mismatch == "digest":
        baseline = baseline.model_copy(update={"baseline_configuration_digest": "f" * 64})
    elif mismatch == "artifact_type":
        baseline = baseline.model_copy(update={"artifact_type": ProfileArtifactType.RAG})
    else:
        store.create_from_draft(
            ProfileVersionDraft(
                version_id="baseline-bogus",
                artifact_type=ProfileArtifactType.ORCHESTRATION,
                artifact_payload={"merge_strategy": "bogus"},
                status=ProfileVersionStatus.ACTIVE,
                created_by="operator",
            ),
            tenant_id="tenant-a",
            task_class="merge-lab",
        )
        baseline = baseline.model_copy(update={"baseline_version_id": "baseline-bogus"})
    objective = sample_w1_objective(baseline=baseline)
    port = HookLabRootPort()
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger())
    result = await _search_controller(store, port, policy, AppendRecordingArchive()).run(objective)
    assert port.requests == []
    assert result.status == "failed"
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "baseline binding rejected"
    assert result.structured_stop_reason.detail == reason
    assert result.resource_accounting == ResourceAccountingEvidence()


def test_default_controller_without_a_durable_accounting_store_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.runtime.execution.budget.owner_accounting_factory import (
        ENV_ACCOUNTING_DB,
        DurableAccountingStoreRequired,
    )

    monkeypatch.delenv(ENV_ACCOUNTING_DB, raising=False)
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    with pytest.raises(DurableAccountingStoreRequired, match=ENV_ACCOUNTING_DB):
        AgentDesignSearchController(  # no production_mode argument: the safe default applies
            archive=InMemoryAgentDesignArchive(),
            static_gate=AgentStaticGate(store),
            strategy=RuleBasedVariantStrategy(),
            experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
            evaluator=lab_evaluator(),
            policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
            task_input="lab-task",
            baseline_merge_strategy=MergeStrategy.LAST_WINS,
            admission_context=lab_admission(),
        )


class SecretLineageStrategy(RuleBasedVariantStrategy):
    """Proposes a draft whose archived form would carry an obviously fake key."""

    def propose(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        baseline: BaselineConfigurationRef,
        baseline_merge_strategy: MergeStrategy,
        context: AgentDesignContext | None = None,
    ) -> AgentCandidateDraft | None:
        draft = super().propose(
            objective=objective,
            search_run_id=search_run_id,
            baseline=baseline,
            baseline_merge_strategy=baseline_merge_strategy,
            context=context,
        )
        assert draft is not None
        return draft.model_copy(update={"lineage_id": "sk-" + "FAKE" * 8})


@pytest.mark.asyncio
async def test_a_secret_bearing_candidate_is_rejected_without_being_archived() -> None:
    port = FinalResponseLabRootPort()
    controller, objective, _, archive = _lab_search(port, strategy=SecretLineageStrategy())

    result = await controller.run(objective)

    assert result.candidate_execution_ref is None
    assert len(port.execution_ids) == 1
    archived = archive.list_candidates_for_objective(objective.objective_id, tenant_id="tenant-a", workspace_id="ws-a")
    assert archived == []
    assert "sk-" + "FAKE" * 8 not in repr(result)
