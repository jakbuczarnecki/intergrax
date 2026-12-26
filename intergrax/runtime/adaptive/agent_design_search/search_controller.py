# © Artur Czarnecki. All rights reserved.

"""W1 AgentDesignSearchController — canonical 17-step bounded search."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.contracts.evaluation_contracts import EvalContractError, EvaluatorKind, EvaluatorOutcomeStatus
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.memory.contracts.experience_consent import ExperiencePublicationGrant
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasContinuationGate,
    AdasTrialObservation,
)
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
    freeze_candidate_record,
    validate_evidence_bundle_against_archive,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
    ComparativeEvaluation,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    SelectionDecision,
    SelectionDecisionKind,
    select_among_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    resolve_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AdasExecutionReference,
    AdasJsonValue,
    AdasW1BaselineRetentionProvenance,
    AgentCandidateDraft,
    AgentCandidateEvaluationResult,
    AgentCandidateEvidenceBundle,
    AgentCandidateRecord,
    AgentCandidateStatus,
    AgentDesignObjective,
    AgentDesignSearchRun,
    ResourceAccountingEvidence,
    SearchSelectionOutcome,
    StructuredSearchStopReason,
    compute_evidence_bundle_digest,
    evidence_bundle_id_for_candidate,
    infer_w1_terminal_evidence_outcome,
)
from intergrax.runtime.adaptive.agent_design_search.experience_completion import (
    AdasExperienceFollowUp,
    AdasSearchExperienceResult,
    ExperiencePublicationResult,
    publish_experience,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetRefusal,
    AdasExperimentScope,
    experiment_limits_from_aggregate,
    is_known_amount,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence, SelectionPolicy
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import (
    OwnerAggregateAccountingAdapter,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasEconomicReport,
    AdasTaskTrial,
    measure_cost_per_verified_success,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import Rubric, RubricAssessorPort
from intergrax.runtime.adaptive.agent_design_search.search_policy import (
    AgentDesignSearchPolicy,
    SearchAdmissionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.secret_rule import find_secret_locations
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    SelectionReport,
    SelectionReportStore,
    build_report_store_from_environment,
    build_selection_report,
    build_w1_selection_report,
    ensure_report_store_durable,
    with_run_status,
)
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import (
    AdasAccountingRefused,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import (
    AgentDesignStrategy,
    ExplainingAgentDesignStrategy,
)
from intergrax.runtime.execution.budget.aggregate_accounting import (
    ConsumptionKind,
    ExecutionAggregateAccounting,
    ModelUsage,
)
from intergrax.runtime.execution.budget.owner_accounting_factory import (
    build_owner_accounting_from_environment,
    ensure_owner_accounting_durable,
)

_LOGGER = logging.getLogger(__name__)

# One search runs the baseline and one candidate; each reserves an equal share of the token allowance.
_ARMS_PER_SEARCH = 2


@dataclass(frozen=True, slots=True)
class ArmMeasurement:
    """Wall time and parallel work measured around one arm dispatch; ``None`` is not measurable."""

    wall_seconds: float | None
    parallel_work: int | None


def _measured_call_seconds(component: object) -> float | None:
    """The component's measured wall time of its drained calls; ``None`` when it did not measure."""
    if not isinstance(component, _ModelCallTiming):
        return None
    try:
        value = component.drain_model_wall_seconds()
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


class _ArmMeter:
    """Measures each arm's wall clock and the peak number of arms in flight while it ran."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._peaks: dict[int, int] = {}
        self._next = 0

    def start(self) -> tuple[int, float | None]:
        try:
            started: float | None = float(self._clock())
        except Exception:
            started = None
        with self._lock:
            token = self._next
            self._next += 1
            self._peaks[token] = 0
            active = len(self._peaks)
            for key in self._peaks:
                self._peaks[key] = max(self._peaks[key], active)
        return token, started

    def finish(self, token: int, started: float | None) -> ArmMeasurement:
        try:
            ended: float | None = float(self._clock())
        except Exception:
            ended = None
        with self._lock:
            peak = self._peaks.pop(token, 0)
        wall: float | None = None
        if started is not None and ended is not None and math.isfinite(ended - started) and ended >= started:
            wall = ended - started
        return ArmMeasurement(wall, peak if peak >= 1 else None)


_RULES_NAMED_IN_DETAIL = frozenset({"scope_mismatch", "baseline_dispatch_mismatch"})


def _binding_rejection_detail(reason: str | None, rule_ids: tuple[str, ...]) -> str:
    named = [rule for rule in rule_ids if rule in _RULES_NAMED_IN_DETAIL]
    explained = str(reason)
    if "scope_mismatch" in named:
        explained = f"{explained}: tenant or workspace differs from the admission context"
    return f"{explained} [{','.join(named)}]" if named else explained


def _reservation_refusal(exc: Exception) -> str:
    if isinstance(exc, AdasAccountingRefused) and isinstance(exc.refusal, AdasBudgetRefusal):
        return str(exc.refusal.value)
    return type(exc).__name__


@dataclass(frozen=True, slots=True)
class AdasAdmissionContext:
    """Authoritative tenant and workspace of the admitted search, independent of the objective."""

    tenant_id: str
    workspace_id: str


@dataclass(frozen=True, slots=True)
class AdasSelectionSettings:
    """W3 gates applied on top of the W1 comparison: they can withdraw a selection, never grant one."""

    policy: SelectionPolicy
    blinding_salt: bytes
    assessor: RubricAssessorPort | None = None
    rubric: Rubric | None = None
    robustness: RobustnessPolicy | None = None
    # Receives the per-run selection report (AHS-W3-04); a sink that fails fails the evaluation.
    report_sink: Callable[[str, SelectionReport], None] | None = None


class AdasTrialHistoryPort(Protocol):
    """Finished candidate trials of one experiment scope, consumed by W5 stopping."""

    def history(self, scope: AdasExperimentScope) -> Sequence[AdasTrialObservation]: ...

    def record(self, scope: AdasExperimentScope, observation: AdasTrialObservation) -> None:
        """Store the trial, replacing an earlier observation of the same ``candidate_id``."""
        ...


@dataclass(frozen=True, slots=True)
class AdasEconomicsSettings:
    """Where the cost-per-verified-success report of one search goes; unknown overhead stays unknown."""

    model_ref: str
    sink: Callable[[str, AdasEconomicReport], None]
    overhead_tokens: float | None
    overhead_monetary: float | None
    tool_ids: frozenset[str] = frozenset()


class AdasBudgetAccountingPort(Protocol):
    """Durable reserve and settle of one experiment scope; the scope is opened by its owner."""

    def reserve(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float,
        monetary: float,
        now: datetime,
    ) -> None: ...

    def settle(
        self,
        scope: AdasExperimentScope,
        execution_id: str,
        *,
        tokens: float | None,
        monetary: float | None,
    ) -> None: ...


@runtime_checkable
class _ModelUsageDrain(Protocol):
    """A strategy or assessor that reports the model calls it made."""

    def drain_model_usages(self) -> Iterable[ModelUsage]: ...


@runtime_checkable
class _ModelCallTiming(Protocol):
    """A component that also reports the measured wall time of the calls it made."""

    def drain_model_wall_seconds(self) -> object: ...


@runtime_checkable
class _ModelCallRecorder(Protocol):
    """An accounting that records model calls."""

    def record_model_call(self, *args: object, **kwargs: object) -> object: ...


def _recorder_of(accounting: object) -> Callable[..., object] | None:
    return accounting.record_model_call if isinstance(accounting, _ModelCallRecorder) else None


@dataclass(frozen=True, slots=True)
class AdasAccountingSettings:
    """Upper bounds reserved for one arm before it is dispatched.

    The token bound also caps the admitted run budget. The monetary bound is a reservation only:
    the execution owner enforces it, and an overshoot is recorded as it happened.
    """

    accounting: AdasBudgetAccountingPort
    max_tokens_per_execution: int
    max_monetary_per_execution: float

    def __post_init__(self) -> None:
        if type(self.max_tokens_per_execution) is not int or self.max_tokens_per_execution <= 0:
            raise ValueError("max_tokens_per_execution must be a positive integer")
        if not is_known_amount(self.max_monetary_per_execution):
            raise ValueError("max_monetary_per_execution must be finite and non-negative")


class AdasExperiencePublisher(Protocol):
    """``AdasExperienceMemory.publish``: its authority consents or denies."""

    def publish(
        self,
        identity: RequestIdentity,
        *,
        objective: AgentDesignObjective,
        candidate_id: str,
        retention: timedelta,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class AdasPublicationSettings:
    """Publication is on only with a Memory-issued grant of an active, recorded LAB consent."""

    publisher: AdasExperiencePublisher
    identity: RequestIdentity
    retention: timedelta
    grant: ExperiencePublicationGrant

    def __init_subclass__(cls, **kwargs: object) -> None:
        raise TypeError("AdasPublicationSettings cannot be subclassed")

    def __post_init__(self) -> None:
        if type(self.grant) is not ExperiencePublicationGrant:
            raise TypeError("publication needs a Memory-issued consent grant")
        if self.grant.scope.tenant_id != self.identity.tenant_id:
            raise ValueError("publication consent does not match the identity tenant")


def _reservation_id(request: AdasRootExecutionRequest) -> str:
    """Accounting key of one arm; Execution's own id exists only after dispatch."""
    return f"{request.search_run_id}:{request.label}"


def _leaf_strings(value: object) -> tuple[str, ...]:
    """String leaves of a nested JSON value (mapping keys excluded)."""
    if isinstance(value, str):
        return (value,)
    if isinstance(value, dict):
        return tuple(text for item in value.values() for text in _leaf_strings(item))
    if isinstance(value, (list, tuple)):
        return tuple(text for item in value for text in _leaf_strings(item))
    return ()


def _selection_record(
    settings: AdasSelectionSettings, decision: SelectionDecision, report_digest: str | None = None
) -> dict[str, AdasJsonValue]:
    # The blinding salt is a secret of the run and is never recorded.
    record: dict[str, AdasJsonValue] = {
        "policy": settings.policy.model_dump(mode="json"),
        "decision_kind": decision.kind.value,
        "decision_digest": decision.decision_digest,
        "assessor_configured": settings.assessor is not None,
        "rubric": (
            None
            if decision.rubric_report is None
            else {
                "objective_id": decision.rubric_report.objective_id,
                "rubric_id": decision.rubric_report.rubric_id,
                "rubric_revision": decision.rubric_report.rubric_revision,
                "rubric_digest": decision.rubric_report.rubric_digest,
                "status": decision.rubric_report.status.value,
                "confidence": decision.rubric_report.confidence,
                "confidence_measured": decision.rubric_report.confidence_measured,
            }
        ),
    }
    if settings.robustness is not None:
        # Thresholds and partition identity the robustness checks ran under; no held-out content.
        record["robustness"] = settings.robustness.record()
    if report_digest is not None:
        # Added only when a report exists, so earlier sealed records keep their exact shape.
        record["selection_report_digest"] = report_digest
    return record


def _combined_outcome(w1: SearchSelectionOutcome, decision: SelectionDecision) -> SearchSelectionOutcome:
    w3 = decision.search_outcome
    if w3 is SearchSelectionOutcome.ABSTAIN:
        return w3
    if w1 is w3 or w1 is not SearchSelectionOutcome.SELECT_CANDIDATE:
        return w1
    # A withdrawn selection abstains: sealing RETAIN_BASELINE would publish a counterexample that
    # the comparison itself did not show.
    return SearchSelectionOutcome.ABSTAIN


def _safety_failed(evaluation: ComparativeEvaluation) -> bool:
    return any(
        item.kind is EvaluatorKind.SAFETY and item.status is EvaluatorOutcomeStatus.FAILED
        for item in evaluation.candidate_run.outcomes
    )


def _verification(
    result: AgentCandidateEvaluationResult,
    decision: SelectionDecision | None,
    *,
    candidate: bool,
) -> AgentCandidateEvaluationResult | None:
    """An arm rejected by the W3 gates, or judged on insufficient evidence, verifies nothing."""
    if decision is None:
        return result
    arm = decision.candidates[0] if candidate else decision.baseline
    if decision.kind is SelectionDecisionKind.INSUFFICIENT_EVIDENCE or arm.scorecard.mandatory_failures:
        return None
    return result


class AgentDesignSearchController:
    """Coordinates ADAS W1 search without direct agent or provider invocation."""

    def __init__(
        self,
        *,
        archive: AgentDesignArchive,
        static_gate: AgentStaticGate,
        strategy: AgentDesignStrategy,
        experiment_bridge: AdasExperimentBridge | None = None,
        production_execution: AdasProductionExecution | None = None,
        evaluator: AgentCandidateEvaluator,
        policy: AgentDesignSearchPolicy,
        task_input: str,
        baseline_merge_strategy: MergeStrategy,
        admission_context: AdasAdmissionContext,
        continuation_gate: AdasContinuationGate | None = None,
        selection: AdasSelectionSettings | None = None,
        trial_history: AdasTrialHistoryPort | None = None,
        economics: AdasEconomicsSettings | None = None,
        accounting: AdasAccountingSettings | None = None,
        publication: AdasPublicationSettings | None = None,
        owner_accounting: ExecutionAggregateAccounting | None = None,
        production_mode: bool = True,
        report_store: SelectionReportStore | None = None,
        experience: AdasExperienceFollowUp | None = None,
    ) -> None:
        if trial_history is not None and continuation_gate is None:
            raise ValueError("trial_history requires a continuation_gate that reads it")
        self._archive = archive
        self._static_gate = static_gate
        self._strategy = strategy
        self._bridge = resolve_experiment_bridge(experiment_bridge, production_execution)
        # Production execution settles and verifies from canonical execution records; the explicit
        # bridge is a test seam whose arms have no execution usage records to re-derive from.
        self._canonical_settlement = production_execution is not None
        self._evaluator = evaluator
        self._policy = policy
        self._task_input = task_input
        self._baseline_merge = baseline_merge_strategy
        self._admission_context = admission_context
        self._continuation_gate = continuation_gate
        self._selection = selection
        self._trial_history = trial_history
        self._economics = economics
        # The Execution-owned aggregate accounting is the default source (AHS-XP-02); the SQLite
        # accounting is only an injected cache of owner records. Without an injected owner, the
        # owner is composed from the environment (durable store and price table). ``production_mode``
        # (default True, the safe mode) refuses a missing durable store and a volatile injected owner;
        # ``production_mode=False`` allows an in-memory store explicitly, with one warning.
        self._accounting = accounting
        if owner_accounting is not None:
            ensure_owner_accounting_durable(owner_accounting, production_mode=production_mode)
            owner = owner_accounting
        else:
            owner = build_owner_accounting_from_environment(production_mode=production_mode)
        self._owner_default = OwnerAggregateAccountingAdapter(owner)
        # Every search persists its per-run report here (PS 30.11: retrievable after restart). Production
        # mode refuses a volatile store; without an injected store the SQLite file named by the environment
        # (INTERGRAX_SELECTION_REPORT_DB, else INTERGRAX_AGGREGATE_ACCOUNTING_DB) is used.
        if report_store is not None:
            ensure_report_store_durable(report_store, production_mode=production_mode)
            self._report_store: SelectionReportStore = report_store
        else:
            self._report_store = build_report_store_from_environment(production_mode=production_mode)
        if publication is not None and type(publication) is not AdasPublicationSettings:
            raise TypeError("publication must be AdasPublicationSettings built from a consent grant")
        self._publication = publication
        self._experience = experience
        self._experience_results: dict[str, AdasSearchExperienceResult] = {}
        self._arm_meter = _ArmMeter()

    @property
    def selection_reports(self) -> SelectionReportStore:
        return self._report_store

    async def run(self, objective: AgentDesignObjective) -> AgentDesignSearchRun:
        arms: list[AdasTaskTrial] = []
        search_run_id = f"run_{uuid.uuid4().hex[:24]}"
        try:
            result = await self._search(objective, search_run_id, arms)
        except BaseException:
            self._report_economics(search_run_id, False, arms)
            self._complete_experience(objective, search_run_id, None)
            raise
        self._report_economics(search_run_id, result.status == "completed", arms)
        self._complete_experience(objective, search_run_id, result)
        return result

    async def _search(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        arms: list[AdasTaskTrial],
    ) -> AgentDesignSearchRun:
        started = datetime.now(UTC)
        tenant_id = self._admission_context.tenant_id
        workspace_id = self._admission_context.workspace_id

        baseline_check = self._static_gate.validate_baseline_binding(
            objective.baseline,
            objective=objective,
            authoritative_tenant_id=tenant_id,
            authoritative_workspace_id=workspace_id,
            task_class=objective.task_class,
            dispatched_merge_strategy=self._baseline_merge,
        )
        if not baseline_check.passed:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="baseline binding rejected",
                detail=_binding_rejection_detail(baseline_check.reason, baseline_check.rule_ids),
            )
        if not self._evaluator.matches_objective(objective):
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="evaluation dataset rejected",
                detail="objective dataset does not match the evaluation dataset [eval_dataset_mismatch]",
            )
        # One root execution per arm: distinct scenario inputs run inside it, and only on a port that does so.
        scenario_inputs = self._evaluator.scenario_dispatches(self._task_input)
        if scenario_inputs is None or (
            scenario_inputs and (not self._bridge.dispatches_scenarios or self._bridge.one_root_per_scenario)
        ):
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="evaluation dataset rejected",
                detail="scenario input differs from the dispatched task input [eval_scenario_input_unbound]",
            )

        search_run = AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="running",
            baseline=objective.baseline,
            resource_accounting=ResourceAccountingEvidence(),
            started_at=started,
        )

        admission, stop = self._policy.admit_search_root(search_run_id=search_run_id)
        if admission is not SearchAdmissionOutcome.ADMITTED:
            detail = stop.detail if stop and stop.detail else str(admission.value)
            return self._admission_stopped_run(objective, search_run, started, admission, detail)

        baseline_request = AdasRootExecutionRequest(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_input=self._task_input,
            merge_strategy=self._baseline_merge,
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            label="baseline",
            admitted_run_budget=self._policy.admitted_run_budget,
            scenario_inputs=scenario_inputs,
        )
        try:
            baseline_request = self._reserve(objective, baseline_request)
        except Exception as exc:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="budget reservation refused",
                detail=_reservation_refusal(exc),
            )
        self._policy.mark_dispatched()
        baseline_exec = await self._run_dispatched_arm(objective, arms, baseline_request)
        if not baseline_exec.succeeded:
            accounting = self._account_failed_arm(baseline_exec)
            if self._policy.cancelled:
                return self._cancelled_run(
                    objective,
                    search_run,
                    started,
                    "cancelled during baseline execution",
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id or None,
                )
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="baseline execution failed",
                detail=self._with_ledger_cause(baseline_exec.failure_reason or "unknown"),
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id or None,
            )
        accounting = self._policy.reconcile_execution(
            tokens=baseline_exec.tokens_consumed,
            monetary=baseline_exec.monetary_consumed,
            execution_id=baseline_exec.execution_id,
        )
        if not self._policy.accounting_reconciled:
            return self._accounting_failed_run(
                objective,
                search_run_id,
                started,
                accounting,
                baseline_exec.execution_id,
                None,
                generated=(),
                detail=self._with_ledger_cause("baseline execution accounting incomplete"),
            )
        # A cancelled search proposes and stores nothing; incomplete accounting above still wins.
        if self._policy.cancelled:
            return self._cancelled_run(
                objective,
                search_run,
                started,
                "cancelled during baseline execution",
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
            )
        blocked_by: tuple[str, ...] = ()
        try:
            if isinstance(self._strategy, ExplainingAgentDesignStrategy):
                proposal = self._strategy.propose_explained(
                    objective=objective,
                    search_run_id=search_run_id,
                    baseline=objective.baseline,
                    baseline_merge_strategy=self._baseline_merge,
                )
                draft, blocked_by = proposal.draft, proposal.blocked_by
            else:
                draft = self._strategy.propose(
                    objective=objective,
                    search_run_id=search_run_id,
                    baseline=objective.baseline,
                    baseline_merge_strategy=self._baseline_merge,
                )
        except Exception as exc:
            # Only the exception type is evidence; messages may carry sensitive data.
            if self._policy.cancelled:
                return self._cancelled_run(
                    objective,
                    search_run,
                    started,
                    "cancelled during baseline execution",
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                )
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="candidate proposal failed",
                detail=type(exc).__name__,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
            )
        call_error = self._account_model_calls(objective, search_run_id, ConsumptionKind.PROPOSAL_CALL, self._strategy)
        if call_error is not None:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="model call accounting failed",
                detail=call_error,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
            )
        if draft is None:
            if self._policy.cancelled:
                return self._cancelled_run(
                    objective,
                    search_run,
                    started,
                    "cancelled during baseline execution",
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                )
            # Verified counterexamples withheld the only candidate: a deliberate abstention, not a failure.
            if blocked_by:
                return self._completed_run(
                    objective,
                    search_run_id,
                    started,
                    SearchSelectionOutcome.ABSTAIN,
                    accounting,
                    baseline_exec.execution_id,
                    None,
                    generated=(),
                    stop_reason=f"experience_counterexample:{','.join(blocked_by)}",
                )
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="candidate proposal failed",
                detail="strategy returned no candidate",
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
            )

        def stopped_at_static_gate(exc: Exception) -> AgentDesignSearchRun:
            if self._policy.cancelled:
                return self._cancelled_run(
                    objective,
                    search_run,
                    started,
                    "cancelled before static gate was concluded",
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                    generated=(draft.candidate_id,),
                )
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="candidate static gate stage failed",
                detail=type(exc).__name__,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                generated=(draft.candidate_id,),
            )

        # A foreign-scope draft is rejected by the gate and never written under the authoritative scope.
        in_scope = draft.tenant_id == tenant_id and draft.workspace_id == workspace_id
        try:
            if in_scope:
                draft_record = self._record_from_draft(draft, objective, sequence=0, status=AgentCandidateStatus.DRAFT)
                # A record that would carry a secret is never written; the run result records the rejection.
                in_scope = not any(find_secret_locations(draft_record.model_dump(mode="json")))
                if in_scope:
                    self._archive.append_candidate_snapshot(
                        draft_record, tenant_id=tenant_id, workspace_id=workspace_id
                    )
            gate = self._static_gate.validate_candidate(
                draft,
                objective=objective,
                search_run=search_run,
                authoritative_tenant_id=tenant_id,
                authoritative_workspace_id=workspace_id,
            )
            if gate.passed or in_scope:
                gated_record = self._record_from_draft(
                    draft,
                    objective,
                    sequence=1,
                    status=(
                        AgentCandidateStatus.STATIC_GATE_PASSED
                        if gate.passed
                        else AgentCandidateStatus.STATIC_GATE_FAILED
                    ),
                    static_gate=gate.as_record_payload(),
                    rejection_reason=None if gate.passed else gate.reason,
                )
                self._archive.append_candidate_snapshot(gated_record, tenant_id=tenant_id, workspace_id=workspace_id)
        except Exception as exc:
            return stopped_at_static_gate(exc)
        if not gate.passed:
            if self._policy.cancelled:
                return self._cancelled_run(
                    objective,
                    search_run,
                    started,
                    "cancelled before static gate rejection was concluded",
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                    generated=(draft.candidate_id,),
                )
            history_error = self._record_trial(
                objective,
                AdasTrialObservation(
                    candidate_id=draft.candidate_id,
                    gate_passed=False,
                    tokens_consumed=0.0,
                    monetary_consumed=0.0,
                ),
            )
            if history_error is not None:
                return self._failed_run(
                    objective=objective,
                    search_run_id=search_run_id,
                    started=started,
                    reason="trial history recording failed",
                    detail=history_error,
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                    generated=(draft.candidate_id,),
                )
            return self._completed_run(
                objective,
                search_run_id,
                started,
                SearchSelectionOutcome.ABSTAIN,
                accounting,
                baseline_exec.execution_id,
                None,
                generated=(draft.candidate_id,),
                stop_reason=gate.reason,
            )

        admission, stop = self._policy.admit_search_root(
            search_run_id=search_run_id,
            candidate_id=draft.candidate_id,
        )
        # A refused admission keeps its own terminal outcome; the value stop only applies to an admissible trial.
        if admission is SearchAdmissionOutcome.ADMITTED and self._continuation_gate is not None:
            scope = AdasExperimentScope.from_envelope(objective.envelope)
            try:
                value_gate = self._continuation_gate
                if self._trial_history is not None:
                    recorded = tuple(self._trial_history.history(scope))
                    value_gate = replace(value_gate, history=value_gate.history + recorded)
                continuation = value_gate.decide(scope)
            except Exception as exc:
                return self._failed_run(
                    objective=objective,
                    search_run_id=search_run_id,
                    started=started,
                    reason="continuation decision failed",
                    detail=type(exc).__name__,
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                    generated=(draft.candidate_id,),
                )
            if continuation.stop_reason is not None:
                return self._completed_run(
                    objective,
                    search_run_id,
                    started,
                    SearchSelectionOutcome.ABSTAIN,
                    accounting,
                    baseline_exec.execution_id,
                    None,
                    generated=(draft.candidate_id,),
                    stop_reason=f"early_stop_{continuation.stop_reason.value}",
                )
        if admission is not SearchAdmissionOutcome.ADMITTED:
            detail = stop.detail if stop and stop.detail else str(admission.value)
            return self._admission_stopped_run(
                objective,
                search_run,
                started,
                admission,
                detail,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                generated=(draft.candidate_id,),
            )

        candidate_request = AdasRootExecutionRequest(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            task_input=self._task_input,
            merge_strategy=draft.configuration_delta.replacement_value,
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            label="candidate",
            admitted_run_budget=self._policy.admitted_run_budget,
            scenario_inputs=scenario_inputs,
        )
        try:
            candidate_request = self._reserve(objective, candidate_request)
        except Exception as exc:
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="budget reservation refused",
                detail=_reservation_refusal(exc),
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                generated=(draft.candidate_id,),
            )
        self._policy.mark_dispatched()
        try:
            candidate_exec = await self._run_dispatched_arm(objective, arms, candidate_request)
        except BaseException:
            # Cancelled mid-dispatch: consumption is unknown and stays unknown in the history.
            self._record_trial(
                objective,
                AdasTrialObservation(candidate_id=draft.candidate_id, gate_passed=True, unevaluated=True),
            )
            raise

        def unevaluated_trial_note(evaluated_so_far: ComparativeEvaluation | None = None) -> str:
            history_error = self._record_trial(
                objective,
                AdasTrialObservation(
                    candidate_id=draft.candidate_id,
                    gate_passed=True,
                    unevaluated=True,
                    evaluation=None if evaluated_so_far is None else evaluated_so_far.candidate_result,
                    safety_violation=evaluated_so_far is not None and _safety_failed(evaluated_so_far),
                    tokens_consumed=candidate_exec.tokens_consumed,
                    monetary_consumed=candidate_exec.monetary_consumed,
                ),
            )
            return "" if history_error is None else f" (trial history recording failed: {history_error})"

        if not candidate_exec.succeeded:
            history_note = unevaluated_trial_note()
            accounting = self._account_failed_arm(candidate_exec)
            if self._policy.cancelled:
                return self._cancelled_run(
                    objective,
                    search_run,
                    started,
                    "cancelled during candidate execution",
                    accounting=accounting,
                    baseline_ref=baseline_exec.execution_id,
                    candidate_ref=candidate_exec.execution_id or None,
                    generated=(draft.candidate_id,),
                )
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="candidate execution failed",
                detail=self._with_ledger_cause(candidate_exec.failure_reason or "unknown") + history_note,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                candidate_ref=candidate_exec.execution_id or None,
                generated=(draft.candidate_id,),
            )
        accounting = self._policy.reconcile_execution(
            tokens=candidate_exec.tokens_consumed,
            monetary=candidate_exec.monetary_consumed,
            execution_id=candidate_exec.execution_id,
        )
        if not self._policy.accounting_reconciled:
            return self._accounting_failed_run(
                objective,
                search_run_id,
                started,
                accounting,
                baseline_exec.execution_id,
                candidate_exec.execution_id,
                generated=(draft.candidate_id,),
                detail=self._with_ledger_cause("candidate execution accounting incomplete") + unevaluated_trial_note(),
            )

        decision: SelectionDecision | None = None
        report: SelectionReport | None = None
        report_issue: str | None = None

        def keep_report(status: str) -> None:
            """A report built before a later failure is kept, marked with that failure (rejected arms included)."""
            if report is not None:
                error = self._persist_report(search_run_id, with_run_status(report, status))
                if error is not None:
                    _LOGGER.warning("ADAS selection report not persisted: %s", error)

        def cancelled_after_candidate() -> AgentDesignSearchRun:
            keep_report("cancelled")
            return self._cancelled_run(
                objective,
                search_run,
                started,
                "cancelled during candidate execution or evaluation",
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                candidate_ref=candidate_exec.execution_id,
                generated=(draft.candidate_id,),
            )

        def failed_after_candidate(
            reason: str, exc: Exception, accounting_error: str | None = None
        ) -> AgentDesignSearchRun:
            detail = type(exc).__name__
            if accounting_error is not None:
                detail += f"; assessment accounting failed: {accounting_error}"
            keep_report(f"failed:{reason}")
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason=reason,
                detail=detail,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                candidate_ref=candidate_exec.execution_id,
                generated=(draft.candidate_id,),
            )

        if self._policy.cancelled:
            unevaluated_trial_note()
            return cancelled_after_candidate()
        evaluation: ComparativeEvaluation | None = None
        try:
            evaluation = self._evaluator.evaluate(
                tenant_id=tenant_id,
                candidate_id=draft.candidate_id,
                baseline=AdasArmOutput(
                    execution_id=baseline_exec.execution_id,
                    final_response=baseline_exec.final_response,
                    configuration_digest=objective.baseline.baseline_configuration_digest,
                    tokens_consumed=baseline_exec.tokens_consumed,
                    scenario_outputs=baseline_exec.scenario_outputs,
                ),
                candidate=AdasArmOutput(
                    execution_id=candidate_exec.execution_id,
                    final_response=candidate_exec.final_response,
                    configuration_digest=draft.candidate_configuration_digest,
                    tokens_consumed=candidate_exec.tokens_consumed,
                    scenario_outputs=candidate_exec.scenario_outputs,
                ),
            )
            selection = self._evaluator.select(objective=objective, evaluation=evaluation)
            outcome = selection.outcome
            if self._selection is not None:
                decision, base_arm, candidate_arm = self._decide_robustly(tenant_id, objective, draft, evaluation)
                outcome = _combined_outcome(outcome, decision)
                report = build_selection_report(
                    search_run_id=search_run_id,
                    workspace_id=workspace_id,
                    decision=decision,
                    dataset=evaluation.dataset,
                    baseline=base_arm,
                    candidates=(candidate_arm,),
                    search_outcome=outcome,
                )
            else:
                try:
                    report = build_w1_selection_report(
                        search_run_id=search_run_id,
                        tenant_id=tenant_id,
                        workspace_id=workspace_id,
                        dataset=evaluation.dataset,
                        baseline_id=objective.baseline.baseline_version_id,
                        candidate_id=draft.candidate_id,
                        baseline_run=evaluation.baseline_run,
                        candidate_run=evaluation.candidate_run,
                        outcome=outcome,
                    )
                except Exception as report_exc:
                    # The W1 report is a record, not a decision: its failure does not fail the search.
                    report_issue = f"report_not_built:{type(report_exc).__name__}"
                    _LOGGER.warning("ADAS W1 selection report not built: %s", report_issue)
        except Exception as exc:
            unevaluated_trial_note(evaluation)
            # Assessor calls made before the failure were consumed: they are accounted too.
            accounting_error = self._account_assessment_calls(objective, search_run_id)
            if self._policy.model_calls_charged:
                accounting = self._policy.evidence()
            return failed_after_candidate("evaluation failed", exc, accounting_error)
        call_error = self._account_assessment_calls(objective, search_run_id)
        if self._policy.model_calls_charged:
            accounting = self._policy.evidence()
        verification_error = call_error or self._verify_owner_aggregate(objective)
        if verification_error is not None:
            keep_report("failed:accounting_incomplete")
            return self._accounting_failed_run(
                objective,
                search_run_id,
                started,
                accounting,
                baseline_exec.execution_id,
                candidate_exec.execution_id,
                generated=(draft.candidate_id,),
                detail=verification_error + unevaluated_trial_note(evaluation),
            )
        baseline_eval = evaluation.baseline_result
        candidate_eval = evaluation.candidate_result
        arms[0] = replace(arms[0], verification=_verification(baseline_eval, decision, candidate=False))
        arms[1] = replace(arms[1], verification=_verification(candidate_eval, decision, candidate=True))

        # Recorded before sealing: a safety failure that cannot be remembered must not end in a success.
        # The outcome is added only once the evidence is sealed: an unsealed selection is no success.
        trial = AdasTrialObservation(
            candidate_id=draft.candidate_id,
            gate_passed=True,
            evaluation=candidate_eval,
            safety_violation=_safety_failed(evaluation),
            tokens_consumed=candidate_exec.tokens_consumed,
            monetary_consumed=candidate_exec.monetary_consumed,
        )
        history_error = self._record_trial(objective, trial)
        if history_error is not None:
            keep_report("failed:trial history recording failed")
            return self._failed_run(
                objective=objective,
                search_run_id=search_run_id,
                started=started,
                reason="trial history recording failed",
                detail=history_error,
                accounting=accounting,
                baseline_ref=baseline_exec.execution_id,
                candidate_ref=candidate_exec.execution_id,
                generated=(draft.candidate_id,),
            )

        try:
            evaluated = self._record_from_draft(
                draft,
                objective,
                sequence=2,
                status=AgentCandidateStatus.EVALUATED,
                static_gate=gate.as_record_payload(),
                evaluation=candidate_eval.model_dump(mode="json"),
            )
            self._archive.append_candidate_snapshot(evaluated, tenant_id=tenant_id, workspace_id=workspace_id)

            now = datetime.now(UTC)
            cost_report: dict[str, AdasJsonValue] | None = None
            retention: AdasW1BaselineRetentionProvenance | None = None
            if (
                outcome is SearchSelectionOutcome.SELECT_CANDIDATE
                and accounting.tokens_consumed is not None
                and accounting.monetary_consumed is not None
                and accounting.root_executions_consumed is not None
            ):
                cost_report = {
                    "accounting_evidence_ref": f"acct_{search_run_id}",
                    "completeness": "complete",
                    "tokens_consumed": accounting.tokens_consumed,
                    "monetary_consumed": accounting.monetary_consumed,
                    "root_executions_consumed": accounting.root_executions_consumed,
                    "candidate_id": draft.candidate_id,
                    "objective_id": objective.objective_id,
                    "search_run_id": search_run_id,
                    "tenant_id": tenant_id,
                    "workspace_id": workspace_id,
                    "baseline_execution_ref": {"execution_id": baseline_exec.execution_id},
                    "candidate_execution_ref": {"execution_id": candidate_exec.execution_id},
                    "aggregate_limits": objective.aggregate_limits.model_dump(mode="json"),
                    "accepted_scope_ref": objective.envelope.accepted_scope_ref,
                }
            elif outcome is SearchSelectionOutcome.RETAIN_BASELINE:
                retention = AdasW1BaselineRetentionProvenance(
                    baseline_version_id=objective.baseline.baseline_version_id,
                    baseline_configuration_digest=objective.baseline.baseline_configuration_digest,
                    candidate_id=draft.candidate_id,
                    objective_id=objective.objective_id,
                    search_run_id=search_run_id,
                    tenant_id=tenant_id,
                    workspace_id=workspace_id,
                    baseline_execution_ref=AdasExecutionReference(execution_id=baseline_exec.execution_id),
                    evaluation_ref=evaluation.baseline_run.result_digest,
                )
            bundle = AgentCandidateEvidenceBundle(
                bundle_id=evidence_bundle_id_for_candidate(draft.candidate_id),
                candidate_id=draft.candidate_id,
                objective_id=objective.objective_id,
                search_run_id=search_run_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                created_by=objective.created_by,
                created_at=now,
                assembled_at=now,
                candidate_record=evaluated,
                baseline_configuration_digest=objective.baseline.baseline_configuration_digest,
                candidate_configuration_digest=draft.candidate_configuration_digest,
                selection_outcome=outcome,
                baseline_evaluation_result=baseline_eval,
                evaluation_result=candidate_eval,
                cost_report=cost_report,
                w1_baseline_retention_provenance=retention,
                terminal_evidence_outcome=infer_w1_terminal_evidence_outcome(
                    evaluated,
                    has_evaluation=True,
                    gate_passed=True,
                ),
                sealed=True,
                selection_policy=(
                    None
                    if self._selection is None or decision is None
                    else _selection_record(self._selection, decision, None if report is None else report.report_digest)
                ),
                static_gate_result=dict(gate.as_record_payload()),
                objective_digest=hashlib.sha256(canonical_json_bytes(objective.model_dump(mode="json"))).hexdigest(),
                dataset_content_digest=objective.dataset_content_digest,
                eval_dataset=evaluation.dataset,
                baseline_eval_run=evaluation.baseline_run,
                candidate_eval_run=evaluation.candidate_run,
                objective=objective,
                baseline_scenario_outputs=evaluation.baseline_outputs,
                candidate_scenario_outputs=evaluation.candidate_outputs,
            )
            bundle = bundle.model_copy(update={"bundle_digest": compute_evidence_bundle_digest(bundle)})
            validate_evidence_bundle_against_archive(bundle, evaluated)
            if self._policy.cancelled:
                return cancelled_after_candidate()
            self._archive.append_sealed_evidence_bundle(bundle, tenant_id=tenant_id, workspace_id=workspace_id)
        except Exception as exc:
            return failed_after_candidate("evidence sealing failed", exc)

        # Persisted only once the evidence is sealed, so a report never describes a search that sealed nothing.
        report_error = self._persist_report(search_run_id, report)
        if report_error is not None:
            _LOGGER.warning("ADAS selection report not persisted: %s", report_error)
            report_issue = f"report_persistence_failed:{report_error}"

        history_error = self._record_trial(
            objective,
            replace(trial, selection_outcome=outcome, utility_delta=selection.utility_delta),
        )
        if history_error is not None:
            # The evidence is sealed; a history that misses the success only errs on the safe side.
            _LOGGER.warning("ADAS trial outcome not recorded: %s", history_error)
        return self._completed_run(
            objective,
            search_run_id,
            started,
            outcome,
            accounting,
            baseline_exec.execution_id,
            candidate_exec.execution_id,
            generated=(draft.candidate_id,),
            stop_reason=(
                "w1_search_complete"
                if decision is None
                else f"w3_selection:{decision.reason}:{decision.decision_digest}"
            ),
            report_issue=report_issue,
        )

    def _persist_report(self, search_run_id: str, report: SelectionReport | None) -> str | None:
        """Return the exception type name when the report could not be persisted."""
        if report is None:
            return None
        sink = self._report_store.sink
        if self._selection is not None and self._selection.report_sink is not None:
            sink = self._selection.report_sink
        try:
            sink(search_run_id, report)
        except Exception as exc:
            return type(exc).__name__
        return None

    def _decide_robustly(
        self,
        tenant_id: str,
        objective: AgentDesignObjective,
        draft: AgentCandidateDraft,
        evaluation: ComparativeEvaluation,
    ) -> tuple[SelectionDecision, ArmEvidence, ArmEvidence]:
        settings = self._selection
        assert settings is not None
        if settings.rubric is not None and settings.rubric.objective_id != objective.objective_id:
            raise EvalContractError("rubric is bound to another objective")
        baseline = ArmEvidence(
            arm_id=objective.baseline.baseline_version_id,
            run=evaluation.baseline_run,
            outputs={item.scenario_id: item.output_text for item in evaluation.baseline_outputs},
        )
        candidate = ArmEvidence(
            arm_id=draft.candidate_id,
            run=evaluation.candidate_run,
            outputs={item.scenario_id: item.output_text for item in evaluation.candidate_outputs},
            # What the candidate was built from: leakage is judged against this text.
            # Values only: field names are not proposal content.
            proposal_inputs=(draft.design_rationale, *_leaf_strings(draft.model_dump(mode="json"))),
        )
        decision = select_among_candidates(
            tenant_id=tenant_id,
            dataset=evaluation.dataset,
            policy=settings.policy,
            baseline=baseline,
            candidates=(candidate,),
            blinding_salt=settings.blinding_salt,
            assessor=settings.assessor,
            rubric=settings.rubric,
            robustness=settings.robustness,
        )
        return decision, baseline, candidate

    def _record_trial(self, objective: AgentDesignObjective, observation: AdasTrialObservation) -> str | None:
        """Return the exception type name when the trial could not be recorded."""
        if self._trial_history is None:
            return None
        try:
            self._trial_history.record(AdasExperimentScope.from_envelope(objective.envelope), observation)
        except Exception as exc:
            return type(exc).__name__
        return None

    async def _run_dispatched_arm(
        self,
        objective: AgentDesignObjective,
        arms: list[AdasTaskTrial],
        request: AdasRootExecutionRequest,
    ) -> AdasRootExecutionOutcome:
        """Run one arm and keep its cost trace, also when the dispatch is cancelled."""
        token, started = self._arm_meter.start()
        try:
            outcome = await self._run_arm(request)
        except BaseException:
            arms.append(self._task_trial(objective, request.search_run_id, request.label, None))
            self._settle(objective, request, None, self._arm_meter.finish(token, started))
            raise
        measurement = self._arm_meter.finish(token, started)
        settle_error, outcome = self._settle_priced(objective, request, outcome, measurement)
        arms.append(self._task_trial(objective, request.search_run_id, request.label, outcome))
        if settle_error is None:
            return outcome
        # An arm the durable accounting did not take cannot support a success.
        note = f"budget settlement failed: {settle_error}"
        reason = f"{outcome.failure_reason}; {note}" if outcome.failure_reason else note
        return replace(outcome, succeeded=False, failure_reason=reason)

    def _settings(self, objective: AgentDesignObjective) -> AdasAccountingSettings:
        """Injected settings, else the owner port opened with the objective's authorized limits."""
        if self._accounting is not None:
            return self._accounting
        limits = experiment_limits_from_aggregate(objective.aggregate_limits)
        self._owner_default.open_scope(AdasExperimentScope.from_envelope(objective.envelope), limits)
        return AdasAccountingSettings(
            accounting=self._owner_default,
            # Per-arm bound is the whole authorized allowance, so the admitted run budget is not narrowed.
            max_tokens_per_execution=max(1, int(limits.token_allowance)),
            max_monetary_per_execution=limits.monetary_allowance / max(1, limits.max_executions),
        )

    def _reserve(
        self,
        objective: AgentDesignObjective,
        request: AdasRootExecutionRequest,
    ) -> AdasRootExecutionRequest:
        """Charge the upper bound of one arm and cap its run budget to it; raises when refused.

        With the owner default on the production path each arm reserves an equal share of the token allowance (the
        allowance divided by the arms of a search), so the baseline cannot take the whole allowance
        and cause the candidate to be refused, and both arms keep the same run budget.
        """
        settings = self._settings(objective)
        scope = AdasExperimentScope.from_envelope(objective.envelope)
        admitted: RunBudget = request.admitted_run_budget
        tokens = settings.max_tokens_per_execution
        if self._accounting is None and self._canonical_settlement:
            tokens = max(1, tokens // _ARMS_PER_SEARCH)
        if admitted.max_total_tokens is not None:
            tokens = min(tokens, admitted.max_total_tokens)
        settings.accounting.reserve(
            scope,
            _reservation_id(request),
            tokens=tokens,
            monetary=settings.max_monetary_per_execution,
            now=datetime.now(UTC),
        )
        return replace(request, admitted_run_budget=replace(admitted, max_total_tokens=tokens))

    def _settle_priced(
        self,
        objective: AgentDesignObjective,
        request: AdasRootExecutionRequest,
        outcome: AdasRootExecutionOutcome,
        measurement: ArmMeasurement,
    ) -> tuple[str | None, AdasRootExecutionOutcome]:
        """Settle the arm; when the owner prices it, the outcome carries the owner's money.

        The reported money of such an arm is a token proxy, so it is never kept: an arm the owner
        could not price stays unknown.
        """
        error = self._settle(objective, request, outcome, measurement)
        if not (self._canonical_settlement and self._accounting is None and outcome.execution_id):
            return error, outcome
        money = None
        if error is None:
            try:
                records = self._owner_default.read_records(AdasExperimentScope.from_envelope(objective.envelope))
                key = _reservation_id(request)
                money = next((r.actual_monetary for r in records or () if r.execution_id == key), None)
            except Exception as exc:
                error = type(exc).__name__
        bound = outcome.monetary_upper_bound if money is None else None
        return error, replace(outcome, monetary_consumed=money, monetary_upper_bound=bound)

    def _settle(
        self,
        objective: AgentDesignObjective,
        request: AdasRootExecutionRequest,
        outcome: AdasRootExecutionOutcome | None,
        measurement: ArmMeasurement,
    ) -> str | None:
        """Record what the arm consumed (None is unknown); returns the failure type, if any.

        On the owner path the measured wall time and parallel work are passed as measured; a
        missing measurement reaches the owner as ``None`` and leaves the arm unknown.
        """
        try:
            settings = self._settings(objective)
            scope = AdasExperimentScope.from_envelope(objective.envelope)
            if self._canonical_settlement and self._accounting is None and outcome is not None and outcome.execution_id:
                # Tokens and cost are re-read from the canonical execution records, not from the report.
                self._owner_default.settle_from_execution(
                    scope,
                    _reservation_id(request),
                    outcome.execution_id,
                    reported_tokens=outcome.tokens_consumed,
                    wall_seconds=measurement.wall_seconds,
                    parallel_work=measurement.parallel_work,
                )
                return None
            tokens = None if outcome is None else outcome.tokens_consumed
            monetary = None if outcome is None else outcome.monetary_consumed
            if isinstance(settings.accounting, OwnerAggregateAccountingAdapter):
                # The owner carries wall time and parallel work: the measurement goes with the totals
                # and a missing one leaves the arm unknown (never the 0 and 1 defaults).
                settings.accounting.settle(
                    scope,
                    _reservation_id(request),
                    tokens=tokens,
                    monetary=monetary,
                    wall_seconds=measurement.wall_seconds,
                    parallel_work=measurement.parallel_work,
                )
            else:
                # An injected store records no wall time or parallelism dimension; none is invented.
                settings.accounting.settle(scope, _reservation_id(request), tokens=tokens, monetary=monetary)
        except Exception as exc:
            _LOGGER.warning("ADAS budget settlement failed: %s", type(exc).__name__)
            return type(exc).__name__
        return None

    def _publish_experience(
        self,
        objective: AgentDesignObjective,
        candidate_id: str,
        outcome: SearchSelectionOutcome,
    ) -> ExperiencePublicationResult | None:
        """Offer a sealed outcome to Memory; it never changes the search result."""
        return publish_experience(self._publication, objective, candidate_id, outcome)

    def experience_result(self, search_run_id: str) -> AdasSearchExperienceResult | None:
        """What happened to experience after a search of this controller."""
        return self._experience_results.get(search_run_id)

    def _complete_experience(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        run: AgentDesignSearchRun | None,
    ) -> None:
        """After the run is recorded: follow-up for every search, publication for a completed one."""
        scope = (self._admission_context.tenant_id, self._admission_context.workspace_id)
        if (objective.tenant_id, objective.workspace_id) != scope:
            return
        follow_up = (
            None
            if self._experience is None
            else self._experience.after_search(objective=objective, search_run_id=search_run_id, retrieval_enabled=True)
        )
        published: ExperiencePublicationResult | None = None
        if (
            run is not None
            and run.status == "completed"
            and run.selection_outcome is not None
            and len(run.generated_candidate_ids) == 1
        ):
            published = self._publish_experience(objective, run.generated_candidate_ids[0], run.selection_outcome)
        self._experience_results[search_run_id] = AdasSearchExperienceResult(
            search_run_id, follow_up, () if published is None else (published,)
        )

    def _task_trial(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        label: str,
        outcome: AdasRootExecutionOutcome | None,
    ) -> AdasTaskTrial:
        settings = self._economics
        return AdasTaskTrial(
            task_id=objective.objective_id,
            execution_id=(outcome and outcome.execution_id) or f"unattributed:{search_run_id}:{label}",
            model_ref="" if settings is None else settings.model_ref,
            tool_ids=frozenset() if settings is None else settings.tool_ids,
            verification=None,
            tokens_consumed=None if outcome is None else outcome.tokens_consumed,
            monetary_consumed=None if outcome is None else outcome.monetary_consumed,
        )

    def _report_economics(self, search_run_id: str, completed: bool, arms: list[AdasTaskTrial]) -> None:
        settings = self._economics
        if settings is None or not arms:
            return
        # A search that did not complete verified nothing, whatever one of its arms scored.
        if not completed:
            arms = [replace(arm, verification=None) for arm in arms]
        # The report is advisory: failing to deliver it never rewrites the concluded search.
        try:
            report = measure_cost_per_verified_success(
                arms,
                overhead_tokens=settings.overhead_tokens,
                overhead_monetary=settings.overhead_monetary,
            )
            settings.sink(search_run_id, report)
        except Exception as exc:
            _LOGGER.warning("ADAS economic report not delivered: %s", type(exc).__name__)

    def _account_assessment_calls(self, objective: AgentDesignObjective, search_run_id: str) -> str | None:
        return self._account_model_calls(
            objective,
            search_run_id,
            ConsumptionKind.ASSESSMENT_CALL,
            None if self._selection is None else self._selection.assessor,
        )

    def _account_model_calls(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        kind: ConsumptionKind,
        component: object,
    ) -> str | None:
        """Record the model calls a strategy or assessor made through the owner; returns a failure type.

        A component that makes model calls reports them through ``drain_model_usages`` and their
        measured duration through ``drain_model_wall_seconds``. A component that does not report
        the duration is recorded with an unknown wall time (``None``, never zero); one that does not
        report usages makes no accounted call (no production component makes model calls today).
        """
        if not isinstance(component, _ModelUsageDrain):
            return None
        drain = component.drain_model_usages
        try:
            usages: tuple[ModelUsage, ...] = tuple(drain())
            wall_seconds = _measured_call_seconds(component)
            if not usages:
                return None
            record = (
                self._owner_default.record_model_call
                if self._accounting is None
                else _recorder_of(self._accounting.accounting)
            )
            if record is None:
                # The injected accounting cannot record model calls: charge the per-run budget.
                self._policy.charge_model_call(tokens=sum(item.tokens for item in usages), monetary=None)
                return None
            record(
                AdasExperimentScope.from_envelope(objective.envelope),
                f"{search_run_id}:{kind.value}",
                kind,
                usages,
                wall_seconds=wall_seconds,
            )
        except Exception as exc:
            _LOGGER.warning("ADAS model call accounting failed: %s", type(exc).__name__)
            return type(exc).__name__
        return None

    def _verify_owner_aggregate(self, objective: AgentDesignObjective) -> str | None:
        """Re-derive the aggregate from canonical execution records; a mismatch is a failure."""
        if self._accounting is not None or not self._canonical_settlement:
            return None
        verification = self._owner_default.verify(AdasExperimentScope.from_envelope(objective.envelope))
        if verification.ok:
            return None
        return f"aggregate accounting re-derivation failed: {verification.reason}"

    async def _run_arm(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        """Turn an execution port exception into a failed arm; cancellation still propagates."""
        try:
            return await self._bridge.run_configuration_arm(request)
        except Exception as exc:
            # Only the exception type is evidence; messages may carry sensitive data.
            return AdasRootExecutionOutcome(
                execution_id="",
                final_response="",
                effective_merge_strategy=request.merge_strategy,
                succeeded=False,
                tokens_consumed=None,
                monetary_consumed=None,
                failure_reason=type(exc).__name__,
            )

    def _account_failed_arm(self, outcome: AdasRootExecutionOutcome) -> ResourceAccountingEvidence:
        if outcome.execution_id:
            return self._policy.reconcile_execution(
                tokens=outcome.tokens_consumed,
                monetary=outcome.monetary_consumed,
                execution_id=outcome.execution_id,
            )
        return self._policy.record_unattributed_dispatch(
            tokens=outcome.tokens_consumed,
            monetary=outcome.monetary_consumed,
        )

    def _with_ledger_cause(self, detail: str) -> str:
        if self._policy.ledger_error is None:
            return detail
        return f"{detail} (ledger consume error: {self._policy.ledger_error})"

    def _record_from_draft(
        self,
        draft,
        objective: AgentDesignObjective,
        *,
        sequence: int,
        status: AgentCandidateStatus,
        static_gate: dict | None = None,
        evaluation: dict | None = None,
        rejection_reason: str | None = None,
    ) -> AgentCandidateRecord:
        record = AgentCandidateRecord(
            snapshot_id=f"snap_{draft.candidate_id}_{sequence}",
            sequence=sequence,
            candidate_id=draft.candidate_id,
            objective_id=objective.objective_id,
            search_run_id=draft.search_run_id,
            tenant_id=draft.tenant_id,
            workspace_id=draft.workspace_id,
            lineage_id=draft.lineage_id,
            status=status,
            envelope=objective.envelope,
            baseline=draft.baseline,
            candidate_configuration_digest=draft.candidate_configuration_digest,
            configuration_delta=draft.configuration_delta,
            created_by=objective.created_by,
            created_at=draft.created_at,
            static_gate_result=static_gate,
            evaluation_result=evaluation,
            rejection_reason=rejection_reason,
        )
        return freeze_candidate_record(record)

    def _completed_run(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        started: datetime,
        outcome: SearchSelectionOutcome,
        accounting: ResourceAccountingEvidence,
        baseline_ref: str | None,
        candidate_ref: str | None,
        *,
        generated: tuple[str, ...],
        stop_reason: str,
        report_issue: str | None = None,
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        # The evidence is sealed, so the search completed; a report that is missing is stated, not hidden.
        reason_code = "completed" if report_issue is None else report_issue.split(":", 1)[0]
        if report_issue is not None:
            stop_reason = f"{stop_reason};{report_issue}"
        return AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="completed",
            baseline=objective.baseline,
            resource_accounting=accounting,
            selection_outcome=outcome,
            started_at=started,
            completed_at=completed,
            generated_candidate_ids=generated,
            baseline_execution_ref=baseline_ref,
            candidate_execution_ref=candidate_ref,
            structured_stop_reason=StructuredSearchStopReason(reason_code=reason_code, detail=stop_reason),
            stop_reason=stop_reason,
        )

    def _accounting_failed_run(
        self,
        objective: AgentDesignObjective,
        search_run_id: str,
        started: datetime,
        accounting: ResourceAccountingEvidence,
        baseline_ref: str,
        candidate_ref: str | None,
        *,
        generated: tuple[str, ...],
        detail: str,
    ) -> AgentDesignSearchRun:
        return self._failed_run(
            objective=objective,
            search_run_id=search_run_id,
            started=started,
            reason="accounting_incomplete",
            detail=detail,
            accounting=accounting,
            baseline_ref=baseline_ref,
            candidate_ref=candidate_ref,
            generated=generated,
        )

    def _admission_stopped_run(
        self,
        objective: AgentDesignObjective,
        search_run: AgentDesignSearchRun,
        started: datetime,
        admission: SearchAdmissionOutcome,
        detail: str,
        *,
        accounting: ResourceAccountingEvidence | None = None,
        baseline_ref: str | None = None,
        generated: tuple[str, ...] = (),
    ) -> AgentDesignSearchRun:
        """Only a requested cancellation is cancelled; every other refused admission is a failure."""
        if admission is SearchAdmissionOutcome.REJECTED_CANCELLED:
            return self._cancelled_run(
                objective,
                search_run,
                started,
                detail,
                accounting=accounting,
                baseline_ref=baseline_ref,
                generated=generated,
            )
        return self._failed_run(
            objective=objective,
            search_run_id=search_run.search_run_id,
            started=started,
            reason=f"admission_rejected_{admission.value.removeprefix('rejected_')}",
            detail=detail,
            accounting=accounting,
            baseline_ref=baseline_ref,
            generated=generated,
        )

    def _failed_run(
        self,
        *,
        objective: AgentDesignObjective,
        search_run_id: str,
        started: datetime,
        reason: str,
        detail: str,
        accounting: ResourceAccountingEvidence | None = None,
        baseline_ref: str | None = None,
        candidate_ref: str | None = None,
        generated: tuple[str, ...] = (),
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        return AgentDesignSearchRun(
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="failed",
            baseline=objective.baseline,
            resource_accounting=accounting or ResourceAccountingEvidence(),
            selection_outcome=SearchSelectionOutcome.ABSTAIN,
            started_at=started,
            completed_at=completed,
            generated_candidate_ids=generated,
            baseline_execution_ref=baseline_ref,
            candidate_execution_ref=candidate_ref,
            structured_stop_reason=StructuredSearchStopReason(reason_code=reason, detail=detail),
            stop_reason=detail,
        )

    def _cancelled_run(
        self,
        objective: AgentDesignObjective,
        search_run: AgentDesignSearchRun,
        started: datetime,
        detail: str,
        *,
        accounting: ResourceAccountingEvidence | None = None,
        baseline_ref: str | None = None,
        candidate_ref: str | None = None,
        generated: tuple[str, ...] = (),
    ) -> AgentDesignSearchRun:
        completed = datetime.now(UTC)
        return AgentDesignSearchRun(
            search_run_id=search_run.search_run_id,
            objective_id=objective.objective_id,
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            task_class=objective.task_class,
            envelope=objective.envelope,
            strategy_name="rule_based_w1_merge",
            status="cancelled",
            baseline=objective.baseline,
            resource_accounting=accounting or ResourceAccountingEvidence(),
            selection_outcome=SearchSelectionOutcome.ABSTAIN,
            started_at=started,
            completed_at=completed,
            generated_candidate_ids=generated,
            baseline_execution_ref=baseline_ref,
            candidate_execution_ref=candidate_ref,
            structured_stop_reason=StructuredSearchStopReason(reason_code="cancelled", detail=detail),
            stop_reason=detail,
        )
