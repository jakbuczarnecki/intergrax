# © Artur Czarnecki. All rights reserved.

"""§5.30 positive and negative W1 LAB behavioral witnesses."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.graph_spec import (
    ApplicationGraphSpec,
    GraphNode,
)
from intergrax.applications.contracts.intent_route import IntentRoute
from intergrax.contracts.admitted_root_governance_identity import AdmittedRootGovernanceIdentity
from intergrax.contracts.agent_run import AgentRunRequest, AgentRunResult
from intergrax.contracts.agent_run_enums import AgentRunStatus
from intergrax.contracts.budget_usage_totals import BudgetUsageTotals
from intergrax.contracts.execution_budget_ledger_port import (
    ChildBudgetAllocationDecision,
    ExecutionBudgetAllocationMode,
    ExecutionBudgetReservationGrant,
)
from intergrax.contracts.execution_identity import ExecutionId, mint_attempt_id, mint_run_id, validate_execution_id
from intergrax.contracts.execution_lineage import build_execution_lineage_attempt_scope
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import InMemoryAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasOperationalEnvelope,
    AgentCandidateDraft,
    AgentCandidateEvidenceBundle,
    AgentCandidateStatus,
    AgentDesignObjective,
    AgentDesignSearchRun,
    AggregateResourceLimits,
    BaselineConfigurationRef,
    ConfigurationDelta,
    ResourceAccountingEvidence,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAdmissionContext,
    AgentDesignSearchController,
)
from intergrax.runtime.adaptive.agent_design_search.search_policy import (
    AgentDesignSearchPolicy,
    SearchAdmissionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_archive import SQLiteAgentDesignArchive
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    merge_strategy_configuration_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedVariantStrategy
from intergrax.runtime.adaptive.contracts import ProfileArtifactType, ProfileVersionDraft, ProfileVersionStatus
from intergrax.runtime.adaptive.profile_version_store import InMemoryProfileVersionStore
from intergrax.runtime.execution.budget.ledger import (
    ROOT_BUDGET_POOL_PARENT,
    InMemoryExecutionBudgetLedger,
    fixed_execution_budget_ledger_factory,
)
from intergrax.runtime.execution.harness_task_execution_port import build_harness_root_task_execution_port
from intergrax.runtime.execution.lineage.persistence import InMemoryExecutionLineagePersistence
from intergrax.runtime.nexus.budget.budget_models import RunBudget as NexusRunBudget
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import Task, TaskContext, TaskState
from intergrax.runtime.task.unified_task_runner import UnifiedTaskRunner
from testing_support.admitted_root_governance_identity import lab_admitted_root_governance_identity
from testing_support.nexus_loop_from_environment import build_nexus_loop_from_environment
from testing_support.uaep_gate_stubs import UaepPipelineStubAgent
from tests.unit.runtime.adaptive.agent_design_search.lab_eval import (
    LAB_DATASET,
    LAB_DATASET_DIGEST,
    lab_admission,
    lab_evaluator,
)

W1_LAB_PER_ROOT_TOKEN_CEILING = 5_000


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


@dataclass(frozen=True, slots=True)
class AdasAggregateCanonicalLedger:
    """ADAS aggregate envelope via canonical ledger admission and reconciliation."""

    _pool: InMemoryExecutionBudgetLedger
    _per_dispatch_token_ceiling: int | None = None

    @classmethod
    def for_objective(
        cls,
        objective: AgentDesignObjective,
        *,
        per_dispatch_token_ceiling: int | None = None,
    ) -> AdasAggregateCanonicalLedger:
        token_cap = int(objective.aggregate_limits.aggregate_token_allowance)
        return cls(
            _pool=InMemoryExecutionBudgetLedger(root_limits=NexusRunBudget(max_total_tokens=token_cap)),
            _per_dispatch_token_ceiling=per_dispatch_token_ceiling,
        )

    def snapshot_root_available(self) -> RunBudget:
        remaining = self._pool.snapshot_root_available()
        tokens = remaining.max_total_tokens
        if tokens is not None and self._per_dispatch_token_ceiling is not None:
            tokens = min(tokens, self._per_dispatch_token_ceiling)
        return RunBudget(max_total_tokens=tokens)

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
        self._pool.ensure_shared_participant(execution_id, parent_execution_id=ROOT_BUDGET_POOL_PARENT)
        self._pool.consume_budget(execution_id, amounts)


class AdasMarkerStubAgent(UaepPipelineStubAgent):
    """Deterministic ADAS lab agent — fixed marker output only."""

    async def run(self, request: AgentRunRequest) -> AgentRunResult:
        _ = request
        return AgentRunResult(status=AgentRunStatus.SUCCEEDED, output=self._prefix)


_ADAS_LAB_CAPABILITY = "adas.merge.lab"


def _adas_lab_registry(*, empty_markers: bool = False) -> AgentRegistry:
    registry = AgentRegistry()
    marker_a = "" if empty_markers else "ADAS_MARKER_A"
    marker_b = "" if empty_markers else "ADAS_MARKER_B"
    registry.register(
        AdasMarkerStubAgent(
            agent_id="adas_lab_agent_a",
            capability=_ADAS_LAB_CAPABILITY,
            prefix=marker_a,
            answer_separator="",
            extra_capabilities=(_ADAS_LAB_CAPABILITY,),
            always_match=True,
            description="ADAS W1 lab agent A",
        )
    )
    registry.register(
        AdasMarkerStubAgent(
            agent_id="adas_lab_agent_b",
            capability=_ADAS_LAB_CAPABILITY,
            prefix=marker_b,
            answer_separator="",
            extra_capabilities=(_ADAS_LAB_CAPABILITY,),
            always_match=True,
            description="ADAS W1 lab agent B",
        )
    )
    return registry


def _adas_lab_environment(*, merge_strategy: MergeStrategy) -> ApplicationEnvironmentProfile:
    base = ApplicationEnvironmentProfile.lab_defaults(profile_id="adas.w1.merge.lab")
    return base.model_copy(
        update={
            "graph_spec": ApplicationGraphSpec(
                nodes=[
                    GraphNode(agent_id="adas_lab_agent_a"),
                    GraphNode(agent_id="adas_lab_agent_b"),
                ],
                edges=[],
                trigger_capabilities=[_ADAS_LAB_CAPABILITY],
            ),
            "orchestration_profile": base.orchestration_profile.model_copy(
                update={
                    "classifier_kind": "rules",
                    "merge_strategy": merge_strategy.value,
                    "intent_routes": [
                        IntentRoute(
                            capability=_ADAS_LAB_CAPABILITY,
                            keywords=["lab", "merge", "adas"],
                        ),
                    ],
                },
            ),
        },
    )


def _governance_identity(task: Task) -> AdmittedRootGovernanceIdentity:
    workspace_raw = task.metadata.get("workspace_id")
    workspace = workspace_raw.strip() if isinstance(workspace_raw, str) else ""
    if not workspace:
        raise ValueError("ADAS lab task requires metadata workspace_id")
    principal = (task.user_id or "").strip()
    if not principal:
        raise ValueError("ADAS lab task requires user_id")
    return lab_admitted_root_governance_identity(
        tenant_id=task.tenant_id,
        workspace_id=workspace,
        principal_id=principal,
    )


def _root_execution_id(
    lineage: InMemoryExecutionLineagePersistence,
    *,
    tenant_id: str,
    task_id: str,
    run_id: str,
    attempt_id: str,
) -> str:
    scope = build_execution_lineage_attempt_scope(
        tenant_id=tenant_id,
        task_id=task_id,
        run_id=run_id,
        attempt_id=attempt_id,
    )
    page = lineage.list_admissions_for_attempt(scope, limit=32)
    for record in page.admissions:
        if record.parent_execution_id is None:
            return validate_execution_id(record.execution_id)
    raise AssertionError("canonical root execution_id missing from lineage admissions")


class FinalResponseLabRootPort:
    """Canonical harness root execution via UnifiedTaskRunner and Nexus LAB (§5.30)."""

    def __init__(
        self,
        *,
        empty_response: bool = False,
        force_mismatch: bool = False,
    ) -> None:
        self._empty = empty_response
        self._force_mismatch = force_mismatch
        self.execution_ids: list[str] = []
        self._lineage = InMemoryExecutionLineagePersistence()
        self._ledger_by_execution_id: dict[str, InMemoryExecutionBudgetLedger] = {}
        self._admitted_by_execution_id: dict[str, RunBudget] = {}
        self.admitted_dispatch_budgets: list[RunBudget] = []

    def admitted_for_execution(self, execution_id: str) -> RunBudget:
        validated = validate_execution_id(execution_id)
        return self._admitted_by_execution_id[validated]

    def ledger_for_root_execution(self, execution_id: str) -> InMemoryExecutionBudgetLedger:
        """Ledger instance that owned the canonical harness Run for this root execution_id."""
        validated = validate_execution_id(execution_id)
        return self._ledger_by_execution_id[validated]

    def _build_runner(
        self,
        merge_strategy: MergeStrategy,
        admitted_run_budget: RunBudget,
    ) -> tuple[UnifiedTaskRunner, InMemoryExecutionBudgetLedger]:
        run_ledger = InMemoryExecutionBudgetLedger(root_limits=admitted_run_budget)
        ledger_factory = fixed_execution_budget_ledger_factory(run_ledger)
        registry = _adas_lab_registry(empty_markers=self._empty)
        loop = build_nexus_loop_from_environment(
            registry,
            env=_adas_lab_environment(merge_strategy=merge_strategy),
            execution_lineage_persistence=self._lineage,
            execution_budget_ledger_factory=ledger_factory,
            run_budget=admitted_run_budget,
            disable_human_decision_persistence=True,
            disable_task_memory_persistence=True,
            disable_runtime_event_persistence=True,
        )
        harness = build_harness_root_task_execution_port(
            loop,
            execution_budget_ledger_factory=ledger_factory,
            run_budget=admitted_run_budget,
            admit_root_governance_identity=_governance_identity,
        )
        runner = UnifiedTaskRunner(
            harness,
            admitted_governance_identity_for_task=_governance_identity,
        )
        return runner, run_ledger

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        if self._force_mismatch:
            effective = (
                MergeStrategy.CONCAT if request.merge_strategy is MergeStrategy.LAST_WINS else request.merge_strategy
            )
        else:
            effective = request.merge_strategy
        admitted = request.admitted_run_budget
        if admitted.max_total_tokens is not None and admitted.max_total_tokens < 1:
            return AdasRootExecutionOutcome(
                execution_id="",
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                tokens_consumed=None,
                monetary_consumed=None,
                succeeded=False,
                failure_reason="admission rejected",
            )
        self.admitted_dispatch_budgets.append(admitted)
        runner, run_ledger = self._build_runner(request.merge_strategy, admitted)
        task = Task(
            tenant_id=request.tenant_id,
            user_id="operator",
            message=request.task_input,
            context=TaskContext(capability=_ADAS_LAB_CAPABILITY, intent="adas-w1-lab"),
            metadata={"workspace_id": request.workspace_id, "adas_search_run_id": request.search_run_id},
        )
        run_id = mint_run_id()
        attempt_id = mint_attempt_id()
        result = await runner.run_task(task, run_id=run_id, attempt_id=attempt_id)
        if result.state is not TaskState.COMPLETED:
            return AdasRootExecutionOutcome(
                execution_id="",
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                tokens_consumed=None,
                monetary_consumed=None,
                succeeded=False,
                failure_reason=f"root execution state {result.state.value}",
            )
        execution_id = _root_execution_id(
            self._lineage,
            tenant_id=request.tenant_id,
            task_id=task.task_id,
            run_id=run_id,
            attempt_id=attempt_id,
        )
        self.execution_ids.append(execution_id)
        self._ledger_by_execution_id[execution_id] = run_ledger
        self._admitted_by_execution_id[execution_id] = admitted
        tokens = float(result.summary.metrics.total_tokens)
        return AdasRootExecutionOutcome(
            execution_id=execution_id,
            final_response=result.answer or "",
            effective_merge_strategy=effective,
            tokens_consumed=tokens,
            monetary_consumed=0.0,
            succeeded=True,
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


def _build_controller(
    archive,
    *,
    port: FinalResponseLabRootPort | None = None,
    policy: AgentDesignSearchPolicy | None = None,
    objective=None,
    aggregate_ledger: AdasAggregateCanonicalLedger | None = None,
):
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = objective or sample_w1_objective(baseline=baseline)
    port = port or FinalResponseLabRootPort()
    if policy is None:
        ledger = aggregate_ledger or AdasAggregateCanonicalLedger.for_objective(objective)
        policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger)
    return (
        AgentDesignSearchController(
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
        ),
        objective,
        port,
        store,
        baseline,
    )


@pytest.mark.asyncio
async def test_positive_witness_select_candidate_and_archive_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "adas-w1.sqlite3"
    archive = SQLiteAgentDesignArchive(db_path)
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    envelope_cap = int(objective.aggregate_limits.aggregate_token_allowance)
    aggregate = AdasAggregateCanonicalLedger.for_objective(
        objective,
        per_dispatch_token_ceiling=W1_LAB_PER_ROOT_TOKEN_CEILING,
    )
    controller, objective, port, _, _ = _build_controller(
        archive,
        objective=objective,
        aggregate_ledger=aggregate,
    )
    aggregate_before = aggregate._pool.snapshot_root_available().max_total_tokens
    assert aggregate_before is not None
    assert aggregate_before == envelope_cap
    result = await controller.run(objective)
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.baseline_execution_ref != result.candidate_execution_ref
    assert len(port.execution_ids) == 2
    assert len(port.admitted_dispatch_budgets) == 2
    # R12-A — equal per-run admission ceilings within the aggregate envelope
    baseline_admitted = port.admitted_dispatch_budgets[0].max_total_tokens
    candidate_admitted = port.admitted_dispatch_budgets[1].max_total_tokens
    assert baseline_admitted is not None and candidate_admitted is not None
    assert baseline_admitted == candidate_admitted == W1_LAB_PER_ROOT_TOKEN_CEILING
    assert baseline_admitted <= envelope_cap
    assert candidate_admitted <= envelope_cap
    assert 2 * W1_LAB_PER_ROOT_TOKEN_CEILING <= envelope_cap
    assert port.ledger_for_root_execution(port.execution_ids[0]) is not port.ledger_for_root_execution(
        port.execution_ids[1]
    )
    for execution_id in port.execution_ids:
        validated = validate_execution_id(execution_id)
        admitted_for_run = port.admitted_for_execution(validated)
        assert admitted_for_run.max_total_tokens == W1_LAB_PER_ROOT_TOKEN_CEILING
        reserved = port.ledger_for_root_execution(validated).snapshot_reservation_remaining(validated)
        # R12-C — isolated engine ledger tracks each admitted root identity
        assert reserved.max_total_tokens is not None
    aggregate_after = aggregate._pool.snapshot_root_available().max_total_tokens
    assert aggregate_after is not None
    measured = result.resource_accounting.tokens_consumed
    assert measured is not None
    # R12-B — measured consumption fits the ADAS aggregate envelope
    assert measured <= envelope_cap
    # R12-D — two roots reconciled sequentially before SELECT_CANDIDATE
    assert result.resource_accounting.root_executions_consumed == 2
    assert aggregate_after == aggregate_before - int(measured)
    assert result.resource_accounting.monetary_consumed == 0.0

    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT bundle_id FROM adas_evidence_bundles LIMIT 1").fetchone()
    assert row is not None
    bundle_id = row[0]

    archive2 = SQLiteAgentDesignArchive(db_path)
    reloaded = archive2.get_sealed_evidence_bundle(
        bundle_id, tenant_id=objective.tenant_id, workspace_id=objective.workspace_id
    )
    assert reloaded is not None
    assert reloaded.sealed is True
    assert reloaded.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE


@pytest.mark.asyncio
async def test_foreign_tenant_rejected_before_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline, tenant_id="tenant-a")
    gate = AgentStaticGate(store)
    foreign = sample_w1_objective(baseline=baseline, tenant_id="tenant-foreign")
    decision = gate.validate_baseline_binding(
        baseline,
        objective=foreign,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
        task_class=objective.task_class,
    )
    assert not decision.passed


@pytest.mark.asyncio
async def test_invalid_configuration_rejected_before_candidate_dispatch() -> None:
    archive = InMemoryAgentDesignArchive()
    controller, objective, _, store, baseline = _build_controller(archive)
    gate = AgentStaticGate(store)
    now = datetime.now(UTC)
    draft = AgentCandidateDraft(
        candidate_id="cand-bad",
        objective_id=objective.objective_id,
        search_run_id="run-x",
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
        lineage_id="lin-1",
        generated_by="test",
        generation_strategy="rule_based_w1_merge",
        design_rationale="bad",
        baseline=baseline,
        candidate_configuration_digest="f" * 64,
        configuration_delta=ConfigurationDelta(
            prior_value=MergeStrategy.LAST_WINS,
            replacement_value=MergeStrategy.CONCAT,
        ),
        created_at=now,
    )
    search_run = AgentDesignSearchRun(
        search_run_id="run-x",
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
    assert not gate.validate_candidate(
        draft,
        objective=objective,
        search_run=search_run,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
    ).passed


@pytest.mark.asyncio
async def test_exhausted_budget_prevents_second_dispatch() -> None:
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


@pytest.mark.asyncio
async def test_abstain_unacceptable_baseline_and_candidate() -> None:
    port = FinalResponseLabRootPort(empty_response=True)
    archive = InMemoryAgentDesignArchive()
    controller, objective, _, _, _ = _build_controller(archive, port=port)
    result = await controller.run(objective)
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN


@pytest.mark.asyncio
async def test_retain_baseline_no_improvement() -> None:
    port = FinalResponseLabRootPort()
    archive = InMemoryAgentDesignArchive()
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.CONCAT)
    objective = sample_w1_objective(baseline=baseline)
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
        baseline_merge_strategy=MergeStrategy.CONCAT,
        admission_context=lab_admission(),
    )
    result = await controller.run(objective)
    assert result.selection_outcome in {
        SearchSelectionOutcome.RETAIN_BASELINE,
        SearchSelectionOutcome.ABSTAIN,
    }


class _HighTokenLabRootPort(FinalResponseLabRootPort):
    """Reports deterministic high token usage for aggregate exhaustion (R13)."""

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        if not outcome.succeeded:
            return outcome
        return AdasRootExecutionOutcome(
            execution_id=outcome.execution_id,
            final_response=outcome.final_response,
            effective_merge_strategy=outcome.effective_merge_strategy,
            tokens_consumed=10_000.0,
            monetary_consumed=0.0,
            succeeded=True,
        )


@pytest.mark.asyncio
async def test_r13_budget_exhaustion_prevents_select_candidate() -> None:
    archive = InMemoryAgentDesignArchive()
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now + timedelta(hours=1),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    port = _HighTokenLabRootPort()
    controller, objective, port, _, _ = _build_controller(archive, objective=objective, port=port)
    result = await controller.run(objective)
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert len(port.execution_ids) == 1


@pytest.mark.asyncio
async def test_r14_deadline_prevents_additional_controller_dispatch() -> None:
    archive = InMemoryAgentDesignArchive()
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    now = datetime.now(UTC)
    limits = AggregateResourceLimits(
        aggregate_token_allowance=10_000.0,
        aggregate_monetary_allowance=100.0,
        deadline_at=now - timedelta(minutes=5),
    )
    objective = sample_w1_objective(baseline=baseline, limits=limits)
    controller, objective, port, _, _ = _build_controller(archive, objective=objective)
    result = await controller.run(objective)
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert port.execution_ids == []


@pytest.mark.asyncio
async def test_r14_cancellation_prevents_controller_dispatch() -> None:
    archive = InMemoryAgentDesignArchive()
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    ledger = AdasAggregateCanonicalLedger.for_objective(objective)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=ledger)
    policy.request_cancel()
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=AgentStaticGate(store),
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(FinalResponseLabRootPort()),
        evaluator=lab_evaluator(),
        policy=policy,
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
    )
    result = await controller.run(objective)
    assert result.selection_outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert policy.root_executions_consumed == 0


@pytest.mark.asyncio
async def test_r12_ef_missing_vs_zero_telemetry_distinction() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasAggregateCanonicalLedger.for_objective(objective))
    policy.mark_dispatched()
    zero = policy.reconcile_execution(
        tokens=0.0,
        monetary=0.0,
        execution_id="exec_0123456789abcdef0123456789abcdef",
    )
    assert zero.tokens_consumed == 0.0
    blocked, _ = policy.admit_search_root(search_run_id="run-2")
    assert blocked is SearchAdmissionOutcome.ADMITTED

    policy2 = AgentDesignSearchPolicy(objective=objective, ledger=AdasAggregateCanonicalLedger.for_objective(objective))
    policy2.mark_dispatched()
    missing = policy2.reconcile_execution(
        tokens=None,
        monetary=None,
        execution_id="exec_f123456789abcdef0123456789abcdef",
    )
    assert missing.tokens_consumed is None
    refused, _ = policy2.admit_search_root(search_run_id="run-2")
    assert refused is SearchAdmissionOutcome.REJECTED_UNKNOWN_ACCOUNTING


class PartialCandidateTelemetryPort(FinalResponseLabRootPort):
    """Override candidate telemetry without changing canonical LAB composition."""

    def __init__(
        self,
        *,
        candidate_tokens: float | None | object = ...,
        candidate_monetary: float | None | object = ...,
    ) -> None:
        super().__init__()
        self._candidate_tokens = candidate_tokens
        self._candidate_monetary = candidate_monetary
        self.outcomes: list[AdasRootExecutionOutcome] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        if request.label == "candidate" and outcome.succeeded:
            outcome = self._override_candidate_telemetry(outcome)
        self.outcomes.append(outcome)
        return outcome

    def _override_candidate_telemetry(self, outcome: AdasRootExecutionOutcome) -> AdasRootExecutionOutcome:
        tokens = outcome.tokens_consumed if self._candidate_tokens is ... else self._candidate_tokens
        monetary = outcome.monetary_consumed if self._candidate_monetary is ... else self._candidate_monetary
        return AdasRootExecutionOutcome(
            execution_id=outcome.execution_id,
            final_response=outcome.final_response,
            effective_merge_strategy=outcome.effective_merge_strategy,
            tokens_consumed=tokens,  # type: ignore[arg-type]
            monetary_consumed=monetary,  # type: ignore[arg-type]
            succeeded=True,
        )


class SealedAppendRecordingArchive(InMemoryAgentDesignArchive):
    """Record sealed evidence appends without changing archive behaviour."""

    def __init__(self) -> None:
        super().__init__()
        self.sealed_appends: list[AgentCandidateEvidenceBundle] = []

    def append_sealed_evidence_bundle(
        self,
        bundle: AgentCandidateEvidenceBundle,
        *,
        tenant_id: str,
        workspace_id: str,
    ) -> AgentCandidateEvidenceBundle:
        self.sealed_appends.append(bundle)
        return super().append_sealed_evidence_bundle(bundle, tenant_id=tenant_id, workspace_id=workspace_id)


def _observed_total(values: list[float | None]) -> float | None:
    """A search-wide total exists only when every executed arm measured the metric."""
    measured = [value for value in values if value is not None]
    return sum(measured) if len(measured) == len(values) else None


class FailOnNthConsumeLedger:
    """Fail canonical ledger reconciliation on the Nth consume (baseline succeeds, candidate fails)."""

    def __init__(self, inner: AdasAggregateCanonicalLedger, *, fail_on: int) -> None:
        self._inner = inner
        self._fail_on = fail_on
        self._attempts = 0

    def snapshot_root_available(self) -> RunBudget:
        return self._inner.snapshot_root_available()

    def grant_child_budget(
        self,
        *,
        execution_id: ExecutionId,
        parent_execution_id: ExecutionId,
        decision: ChildBudgetAllocationDecision,
    ) -> ExecutionBudgetReservationGrant:
        return self._inner.grant_child_budget(
            execution_id=execution_id,
            parent_execution_id=parent_execution_id,
            decision=decision,
        )

    def release_child_budget(self, execution_id: ExecutionId) -> None:
        self._inner.release_child_budget(execution_id)

    def ensure_shared_participant(
        self,
        execution_id: ExecutionId,
        *,
        parent_execution_id: ExecutionId,
    ) -> None:
        self._inner.ensure_shared_participant(execution_id, parent_execution_id=parent_execution_id)

    def consume_budget(self, execution_id: ExecutionId, amounts: BudgetUsageTotals) -> None:
        self._attempts += 1
        if self._attempts >= self._fail_on:
            raise RuntimeError("ledger consume failed")
        self._inner.consume_budget(execution_id, amounts)


@pytest.mark.parametrize(
    ("port_factory", "ledger_factory"),
    [
        pytest.param(
            lambda: PartialCandidateTelemetryPort(candidate_tokens=None, candidate_monetary=0.0),
            lambda objective: AdasAggregateCanonicalLedger.for_objective(
                objective,
                per_dispatch_token_ceiling=W1_LAB_PER_ROOT_TOKEN_CEILING,
            ),
            id="candidate-partial-tokens",
        ),
        pytest.param(
            lambda: PartialCandidateTelemetryPort(candidate_tokens=1.0, candidate_monetary=None),
            lambda objective: AdasAggregateCanonicalLedger.for_objective(
                objective,
                per_dispatch_token_ceiling=W1_LAB_PER_ROOT_TOKEN_CEILING,
            ),
            id="candidate-partial-monetary",
        ),
        pytest.param(
            lambda: PartialCandidateTelemetryPort(),
            lambda objective: FailOnNthConsumeLedger(
                AdasAggregateCanonicalLedger.for_objective(
                    objective,
                    per_dispatch_token_ceiling=W1_LAB_PER_ROOT_TOKEN_CEILING,
                ),
                fail_on=2,
            ),
            id="candidate-ledger-failure",
        ),
    ],
)
@pytest.mark.asyncio
async def test_incomplete_candidate_accounting_prevents_selection(
    port_factory: Callable[[], PartialCandidateTelemetryPort],
    ledger_factory,
) -> None:
    archive = SealedAppendRecordingArchive()
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    port = port_factory()
    aggregate = ledger_factory(objective)
    controller, objective, _, _, _ = _build_controller(
        archive,
        port=port,
        objective=objective,
        policy=AgentDesignSearchPolicy(objective=objective, ledger=aggregate),
    )
    result = await controller.run(objective)
    assert len(port.execution_ids) == 2
    assert port.execution_ids[0] != port.execution_ids[1]
    assert result.status == "failed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.reason_code == "accounting_incomplete"
    detail = result.structured_stop_reason.detail
    assert detail is not None
    assert "candidate" in detail
    assert result.baseline_execution_ref == port.execution_ids[0]
    assert result.candidate_execution_ref == port.execution_ids[1]
    assert len(result.generated_candidate_ids) == 1
    assert result.resource_accounting == ResourceAccountingEvidence(
        tokens_consumed=_observed_total([item.tokens_consumed for item in port.outcomes]),
        monetary_consumed=_observed_total([item.monetary_consumed for item in port.outcomes]),
        root_executions_consumed=2,
    )

    candidate_id = result.generated_candidate_ids[0]
    scope = {"tenant_id": objective.tenant_id, "workspace_id": objective.workspace_id}
    history = archive.get_candidate_history(candidate_id, **scope)
    assert [record.status for record in history] == [
        AgentCandidateStatus.DRAFT,
        AgentCandidateStatus.STATIC_GATE_PASSED,
    ]
    latest = archive.get_latest_candidate_snapshot(candidate_id, **scope)
    assert latest is not None
    assert latest.status is AgentCandidateStatus.STATIC_GATE_PASSED
    # The public archive contract lists no bundles, so every recorded append is looked up by id.
    sealed = [archive.get_sealed_evidence_bundle(item.bundle_id, **scope) for item in archive.sealed_appends]
    assert sealed == []


class _CancelAfterBaselinePort(FinalResponseLabRootPort):
    """Request search cancellation once the canonical baseline root has completed."""

    def __init__(self) -> None:
        super().__init__()
        self.policy: AgentDesignSearchPolicy | None = None

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        if request.label == "baseline" and self.policy is not None:
            self.policy.request_cancel()
        return outcome


@pytest.mark.asyncio
async def test_cancel_between_arms_prevents_candidate_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    policy = AgentDesignSearchPolicy(objective=objective, ledger=AdasAggregateCanonicalLedger.for_objective(objective))
    port = _CancelAfterBaselinePort()
    port.policy = policy
    archive = SealedAppendRecordingArchive()
    controller, objective, _, _, _ = _build_controller(archive, port=port, objective=objective, policy=policy)
    result = await controller.run(objective)
    assert len(port.execution_ids) == 1
    assert result.status == "cancelled"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.baseline_execution_ref == port.execution_ids[0]
    assert result.candidate_execution_ref is None
    assert result.resource_accounting.root_executions_consumed == 1
    assert result.resource_accounting.tokens_consumed is not None
    assert result.resource_accounting.monetary_consumed == 0.0
    assert archive.sealed_appends == []


@pytest.mark.asyncio
async def test_foreign_tenant_rejected_with_zero_dispatch() -> None:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store)
    objective = sample_w1_objective(baseline=baseline, tenant_id="tenant-foreign")
    gate = AgentStaticGate(store)
    decision = gate.validate_baseline_binding(
        baseline,
        objective=objective,
        authoritative_tenant_id=objective.tenant_id,
        authoritative_workspace_id=objective.workspace_id,
        task_class=objective.task_class,
    )
    assert decision.rule_ids == ("foreign_tenant",)
    port = FinalResponseLabRootPort()
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=InMemoryAgentDesignArchive(),
        static_gate=gate,
        strategy=RuleBasedVariantStrategy(),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(objective=objective, ledger=AdasLabBudgetLedger()),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=AdasAdmissionContext(tenant_id=objective.tenant_id, workspace_id=objective.workspace_id),
    )
    result = await controller.run(objective)
    assert port.admitted_dispatch_budgets == []
    assert result.status == "failed"
    assert result.structured_stop_reason is not None
    assert result.structured_stop_reason.detail == decision.reason


class _TamperedDraftStrategy(RuleBasedVariantStrategy):
    """Return the rule-based draft with selected fields replaced."""

    def __init__(self, update: dict[str, object]) -> None:
        super().__init__()
        self._update = update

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
        )
        assert draft is not None
        return draft.model_copy(update=self._update)


class _DecisionRecordingGate(AgentStaticGate):
    """Record candidate gate decisions without changing them."""

    def __init__(self, store: InMemoryProfileVersionStore) -> None:
        super().__init__(store)
        self.rule_ids: list[tuple[str, ...]] = []

    def validate_candidate(self, draft: AgentCandidateDraft, **scope):
        decision = super().validate_candidate(draft, **scope)
        self.rule_ids.append(decision.rule_ids)
        return decision


async def _run_tampered_draft(
    update: dict[str, object],
    archive: InMemoryAgentDesignArchive,
) -> tuple[AgentDesignSearchRun, AgentDesignObjective, int, list[tuple[str, ...]]]:
    store = InMemoryProfileVersionStore()
    baseline = seed_baseline_profile(store, merge=MergeStrategy.LAST_WINS)
    objective = sample_w1_objective(baseline=baseline)
    port = FinalResponseLabRootPort()
    gate = _DecisionRecordingGate(store)
    controller = AgentDesignSearchController(
        production_mode=False,
        archive=archive,
        static_gate=gate,
        strategy=_TamperedDraftStrategy(update),
        experiment_bridge=AdasExperimentBridge(port),
        evaluator=lab_evaluator(),
        policy=AgentDesignSearchPolicy(
            objective=objective,
            ledger=AdasAggregateCanonicalLedger.for_objective(objective),
        ),
        task_input="lab-task",
        baseline_merge_strategy=MergeStrategy.LAST_WINS,
        admission_context=lab_admission(),
    )
    try:
        result = await controller.run(objective)
    except ValueError:
        pytest.fail("rejected candidate escaped run() instead of ending the search")
    return result, objective, len(port.execution_ids), gate.rule_ids


@pytest.mark.asyncio
async def test_foreign_workspace_candidate_blocks_candidate_dispatch() -> None:
    archive = InMemoryAgentDesignArchive()
    result, objective, roots, rule_ids = await _run_tampered_draft({"workspace_id": "ws-foreign"}, archive)
    assert roots == 1
    assert rule_ids == [("foreign_workspace",)]
    assert result.status == "completed"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "foreign workspace"
    assert result.candidate_execution_ref is None
    for workspace_id in (objective.workspace_id, "ws-foreign"):
        latest = archive.get_latest_candidate_snapshot(
            result.generated_candidate_ids[0], tenant_id=objective.tenant_id, workspace_id=workspace_id
        )
        assert latest is None


@pytest.mark.asyncio
async def test_invalid_configuration_dispatches_baseline_only() -> None:
    archive = InMemoryAgentDesignArchive()
    result, objective, roots, rule_ids = await _run_tampered_draft(
        {"candidate_configuration_digest": "f" * 64}, archive
    )
    assert roots == 1
    assert rule_ids == [("invalid_configuration",)]
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.candidate_execution_ref is None
    latest = archive.get_latest_candidate_snapshot(
        result.generated_candidate_ids[0], tenant_id=objective.tenant_id, workspace_id=objective.workspace_id
    )
    assert latest is not None
    assert latest.status is AgentCandidateStatus.STATIC_GATE_FAILED


class _BothArmsAcceptablePort(FinalResponseLabRootPort):
    """Canonical roots whose answers carry both markers on either arm."""

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        return replace(outcome, final_response="ADAS_MARKER_A ADAS_MARKER_B")


@pytest.mark.asyncio
async def test_insufficient_improvement_retains_baseline_strictly() -> None:
    archive = InMemoryAgentDesignArchive()
    controller, objective, port, _, _ = _build_controller(archive, port=_BothArmsAcceptablePort())
    result = await controller.run(objective)
    assert len(port.execution_ids) == 2
    assert result.status == "completed"
    assert result.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE
    latest = archive.get_latest_candidate_snapshot(
        result.generated_candidate_ids[0],
        tenant_id=objective.tenant_id,
        workspace_id=objective.workspace_id,
    )
    assert latest is not None
    assert latest.evaluation_result is not None
    assert latest.evaluation_result["passed"] is True
    assert objective.min_utility_delta > 0.0


class _OutcomeRecordingPort(FinalResponseLabRootPort):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes: list[AdasRootExecutionOutcome] = []

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        self.outcomes.append(outcome)
        return outcome


@pytest.mark.asyncio
async def test_positive_witness_arm_markers_ids_reload_and_no_promotion(tmp_path: Path) -> None:
    db_path = tmp_path / "adas-w1-witness.sqlite3"
    port = _OutcomeRecordingPort()
    controller, objective, _, store, _ = _build_controller(SQLiteAgentDesignArchive(db_path), port=port)
    versions_before = store.list_versions()
    result = await controller.run(objective)
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    baseline_answer, candidate_answer = (item.final_response for item in port.outcomes)
    assert not ("ADAS_MARKER_A" in baseline_answer and "ADAS_MARKER_B" in baseline_answer)
    assert "ADAS_MARKER_A" in candidate_answer and "ADAS_MARKER_B" in candidate_answer
    assert [result.baseline_execution_ref, result.candidate_execution_ref] == port.execution_ids
    assert port.execution_ids[0] != port.execution_ids[1]
    with sqlite3.connect(db_path) as conn:
        bundle_ids = [row[0] for row in conn.execute("SELECT bundle_id FROM adas_evidence_bundles")]
    assert len(bundle_ids) == 1
    reloaded = SQLiteAgentDesignArchive(db_path).get_sealed_evidence_bundle(
        bundle_ids[0], tenant_id=objective.tenant_id, workspace_id=objective.workspace_id
    )
    assert reloaded is not None
    assert reloaded.sealed is True
    assert reloaded.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert store.list_versions() == versions_before


@pytest.mark.asyncio
async def test_both_arms_use_same_registry_and_authority(monkeypatch: pytest.MonkeyPatch) -> None:
    registries: list[AgentRegistry] = []
    identities: list[AdmittedRootGovernanceIdentity] = []
    build_registry = _adas_lab_registry
    resolve_identity = _governance_identity

    def recording_registry(*, empty_markers: bool = False) -> AgentRegistry:
        registries.append(build_registry(empty_markers=empty_markers))
        return registries[-1]

    def recording_identity(task: Task) -> AdmittedRootGovernanceIdentity:
        identities.append(resolve_identity(task))
        return identities[-1]

    monkeypatch.setitem(globals(), "_adas_lab_registry", recording_registry)
    monkeypatch.setitem(globals(), "_governance_identity", recording_identity)
    controller, objective, port, _, _ = _build_controller(InMemoryAgentDesignArchive())
    await controller.run(objective)
    assert len(port.execution_ids) == 2
    assert len(registries) == 2
    assert sorted(registries[0].list_agent_ids()) == sorted(registries[1].list_agent_ids())
    assert registries[0].list_contracts() == registries[1].list_contracts()
    assert identities
    assert all(identity == identities[0] for identity in identities)
    assert (identities[0].tenant_id, identities[0].workspace_id) == (objective.tenant_id, objective.workspace_id)
