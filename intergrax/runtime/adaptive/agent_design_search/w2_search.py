# © Artur Czarnecki. All rights reserved.

"""W2 propose-probe-compose search: bounded, configuration-only; the single production search path.

One iteration: baseline, at most two single-change candidates, at most one composite. Every stage runs
through ``AdasStageRunner``; selection is the shared W3 selection, dispatch is bounded by the W5
allocation. It adds no execution engine, budget authority or promotion authority, and fails closed.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasStopReason,
    AdasTrialObservation,
    arm_stop_reason,
)
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
    freeze_candidate_record,
)
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import blind_pair
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
    ComparativeEvaluation,
    ComparativeSelection,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    resolve_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.composition import (
    CompositionRejected,
    W2CompositeCandidate,
    W2EvaluatedParent,
    compose_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvaluationResult,
    AgentCandidateRecord,
    AgentCandidateStatus,
    SearchSelectionOutcome,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
    W2CompositeConfigurationDelta,
    W2ConfigurationDelta,
    W2MultiSurfaceConfigurationDelta,
)
from intergrax.runtime.adaptive.agent_design_search.data_lifecycle import AdasDataOperationAuthorizer
from intergrax.runtime.adaptive.agent_design_search.economic_evaluation import (
    AdasEconomicEvaluation,
    evaluate_search_economics,
)
from intergrax.runtime.adaptive.agent_design_search.evidence_export import (
    AdasEvidenceExport,
    export_search_evidence,
)
from intergrax.runtime.adaptive.agent_design_search.experience_completion import (
    AdasExperienceFollowUp,
    AdasSearchExperienceResult,
    ExperiencePublicationResult,
    publish_experience,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_allocation import (
    AdasExperimentProposal,
    allocate_experiments,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioDispatch,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentBudgetGuard,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext, AgentDesignHookVerdict
from intergrax.runtime.adaptive.agent_design_search.model_call_accounting import (
    ModelCallGate,
    ModelCallRefused,
    is_model_backed,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence
from intergrax.runtime.adaptive.agent_design_search.owner_accounting_adapter import OwnerAggregateAccountingAdapter
from intergrax.runtime.adaptive.agent_design_search.pairwise_comparison import (
    ComparisonIdRegistry,
    PairwiseOutcome,
    PairwiseVerdict,
    compare_blinded_pair,
)
from intergrax.runtime.adaptive.agent_design_search.resource_economics import (
    AdasConfigurationOption,
    AdasTaskTrial,
    rank_configurations,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAdmissionContext,
    AdasPublicationSettings,
    _ArmMeter,
    _leaf_strings,
    _selection_record,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasArmCostBound,
    AdasSearchBudgetReport,
    AdasSearchEnvelope,
)
from intergrax.runtime.adaptive.agent_design_search.secret_rule import SECRET_RULE_ID
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    PairwiseReportEntry,
    RunEconomicsSummary,
    SearchRunReport,
    disqualifying_verdicts,
    with_search_run_economics,
    with_search_run_pairwise,
    with_search_run_status,
    with_search_run_winner,
)
from intergrax.runtime.adaptive.agent_design_search.shared_selection import (
    SelectionCandidate,
    SelectionRunScope,
    SharedSelection,
    UnevaluatedCandidate,
    persist_search_run_report,
    select_search_run,
)
from intergrax.runtime.adaptive.agent_design_search.stage_completeness import (
    AdasStageIncompleteError,
    require_stage_completeness,
)
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import (
    AdasStage,
    AdasStageRunner,
    RuntimeBusStageEventSink,
    StageOutcome,
    StageWorkResult,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    StaticGateDecision,
    w2_executed_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import W2_MAX_CANDIDATES_CAP, BlindUniformW2Strategy
from intergrax.runtime.adaptive.agent_design_search.trials import (
    AdasExecutionSettledAccounting,
    AdasReservingAccountingPort,
    AdasTrialStopped,
    W2TrialRunner,
)
from intergrax.runtime.adaptive.agent_design_search.w2_evidence import (
    W2EvaluatedCandidate,
    bundle_outcome,
    seal_w2_bundle,
)
from intergrax.runtime.adaptive.agent_design_search.w2_settings import (
    W2SearchCompositionError,
    W2SearchSettings,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import (
    InMemoryW2Store,
    W2CandidateVerdict,
    W2ResourceAccounting,
    W2SearchResult,
)
from intergrax.runtime.execution.budget.aggregate_accounting import ConsumptionKind

_LOGGER = logging.getLogger(__name__)
_MAX_SINGLES = W2_MAX_CANDIDATES_CAP
_BASELINE = "baseline"
_REF = re.compile(r"[A-Za-z0-9_.:\-/]{1,200}")


class W2ProposalStrategy(Protocol):
    def propose(
        self,
        *,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        baseline_merge_strategy: MergeStrategy,
        baseline_max_parallel_nodes: int | None,
        context: AgentDesignContext,
    ) -> tuple[W2AgentCandidateDraft, ...]: ...


@runtime_checkable
class W2RecallingStrategy(W2ProposalStrategy, Protocol):
    """A strategy whose ``propose`` recalls experience first."""

    def without_experience(self) -> W2ProposalStrategy:
        """The same proposals with no recall, for a protocol that records retrieval as off."""
        ...

    def used_experience_ids(
        self, *, tenant_id: str, workspace_id: str, search_run_id: str, candidate_ids: tuple[str, ...]
    ) -> tuple[str, ...]:
        """The experience the usage journal records for these candidates of one search."""
        ...


class _StageStopped(RuntimeError):
    def __init__(self, outcome: StageOutcome) -> None:
        super().__init__(f"{outcome.stage.value}:{outcome.reason_code}")


@dataclass(frozen=True, slots=True)
class _ArmRuns:
    """The runs of one arm: tuning, validation partition and tuning repeats."""

    tuning: AdasRootExecutionOutcome
    validation: AdasRootExecutionOutcome | None
    repeats: tuple[AdasRootExecutionOutcome, ...]

    @property
    def all(self) -> tuple[AdasRootExecutionOutcome, ...]:
        return (self.tuning, *(() if self.validation is None else (self.validation,)), *self.repeats)


@dataclass(frozen=True, slots=True)
class _Judgement:
    evaluation: ComparativeEvaluation
    selection: ComparativeSelection
    validation: ComparativeEvaluation | None
    repeats: tuple[ComparativeEvaluation, ...]


@dataclass(slots=True)
class _Search:
    objective: W2AgentDesignObjective
    search_run_id: str
    runner: W2TrialRunner
    context: AgentDesignContext
    stages: AdasStageRunner
    scenarios: tuple[AdasScenarioDispatch, ...] = ()
    validation_scenarios: tuple[AdasScenarioDispatch, ...] = ()
    merge: MergeStrategy | None = None
    width: int | None = None
    verdicts: dict[str, W2CandidateVerdict] = field(default_factory=dict)
    baseline: _ArmRuns | None = None
    baseline_arm: ArmEvidence | None = None
    baseline_trials: tuple[AdasTaskTrial, ...] = ()
    evaluated: dict[str, W2EvaluatedCandidate] = field(default_factory=dict)
    used_experience_ids: tuple[str, ...] = ()
    allocation_stop_reason: str | None = None
    report_digest: str | None = None
    report_attempted: bool = False
    sealed_outcomes: dict[str, SearchSelectionOutcome] = field(default_factory=dict)
    # The judgement of an arm, made once when the arm is known.
    judged: dict[str, _Judgement] = field(default_factory=dict)
    observed: set[str] = field(default_factory=set)
    model_calls: ModelCallGate | None = None


class W2DesignSearchController:
    def __init__(
        self,
        *,
        settings: W2SearchSettings,
        archive: AgentDesignArchive,
        store: InMemoryW2Store,
        static_gate: AgentStaticGate,
        strategy: W2ProposalStrategy,
        experiment_bridge: AdasExperimentBridge | None = None,
        production_execution: AdasProductionExecution | None = None,
        evaluator: AgentCandidateEvaluator,
        ledger: ExecutionBudgetLedgerPort,
        accounting: AdasReservingAccountingPort,
        cost_bound: AdasArmCostBound | None = None,
        task_input: str,
        admission_context: AdasAdmissionContext,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        publication: AdasPublicationSettings | None = None,
        experience: AdasExperienceFollowUp | None = None,
        # W5-03 objective stop between the arms of one search. Off by default: it makes the evidence
        # depend on the trial width (W2-03) and shortens the blind control arm (W7).
        stop_probing_on_objective: bool = False,
        # Decides and audits evidence exports; without it this controller exports nothing.
        export_authorizer: AdasDataOperationAuthorizer | None = None,
    ) -> None:
        self._stop_probing_on_objective = stop_probing_on_objective
        self._export_authorizer = export_authorizer
        settings.require_composition(
            archive=archive,
            store=store,
            accounting=accounting,
            experiment_bridge=experiment_bridge,
            production_execution=production_execution,
            evaluator=evaluator,
            task_input=task_input,
        )
        if settings.protocol.experience_retrieval_enabled and not isinstance(strategy, W2RecallingStrategy):
            raise W2SearchCompositionError("the protocol has retrieval on and the strategy recalls no experience")
        self._settings = settings
        self._archive = archive
        self._store = store
        self._gate = static_gate
        self._strategy = strategy
        self._bridge = resolve_experiment_bridge(experiment_bridge, production_execution)
        self._evaluator = evaluator
        self._ledger = ledger
        self._accounting = accounting
        self._cost_bound = cost_bound
        self._task_input = task_input
        self._context = admission_context
        self._clock = clock
        self._cancelled = False
        self._budget_reports: dict[str, AdasSearchBudgetReport] = {}
        if publication is not None and type(publication) is not AdasPublicationSettings:
            raise TypeError("publication must be AdasPublicationSettings built from a consent grant")
        self._publication = publication
        self._experience = experience
        self._experience_results: dict[str, AdasSearchExperienceResult] = {}

    def request_cancel(self) -> None:
        self._cancelled = True

    def experience_result(self, search_run_id: str) -> AdasSearchExperienceResult | None:
        """What happened to experience after a search of this controller."""
        return self._experience_results.get(search_run_id)

    def budget_report(self, search_run_id: str) -> AdasSearchBudgetReport | None:
        """The envelope-versus-consumption report of a search finished by this controller."""
        return self._budget_reports.get(search_run_id)

    def export_evidence(
        self,
        identity: RequestIdentity,
        objective: W2AgentDesignObjective,
        search_run_id: str,
        *,
        operation_id: str,
    ) -> AdasEvidenceExport:
        """The redacted, digest-bound evidence of one search of this controller's tenant and workspace."""
        return export_search_evidence(
            identity,
            authorizer=self._export_authorizer,
            operation_id=operation_id,
            tenant_id=self._context.tenant_id,
            workspace_id=self._context.workspace_id,
            objective_id=objective.objective_id,
            search_run_id=search_run_id,
            archive=self._archive,
            stage_records=self._settings.stage_records,
            reports=self._settings.report_store,
            budget_store=self._settings.budget_store,
            accounting=self._accounting,
            accepted_scope_ref=objective.envelope.accepted_scope_ref,
            now=self._clock(),
        )

    async def run(self, objective: W2AgentDesignObjective) -> W2SearchResult:
        """Return and persist the terminal result; every failure abstains."""
        search = self._open(objective)
        # A search of a foreign scope is refused before anything is read or written.
        scope = (self._context.tenant_id, self._context.workspace_id)
        if (objective.tenant_id, objective.workspace_id) != scope:
            result = self._result(search, "failed", "baseline_binding_rejected", detail="scope_mismatch")
            self._budget_reports[search.search_run_id] = search.runner.budget_report()
            return result
        try:
            result = await self._search(search)
        except asyncio.CancelledError:
            result = self._result(search, "cancelled", "cancelled", detail="task cancelled")
            self._finish(search, result)
            raise
        except AdasTrialStopped as stop:
            # A stop the runner did not record itself (an arm request that could not be built).
            search.runner.note_stop(stop, ())
            status = "cancelled" if stop.reason == "cancelled" else "failed"
            result = self._result(search, status, stop.reason, detail=stop.detail)
        except ModelCallRefused as refused:
            # The proposal call was not dispatched.
            reason = str(refused)
            stop_reason = reason if reason == "budget_exhausted" else "model_call_refused"
            result = self._result(search, "completed", stop_reason, detail=reason)
        except _StageStopped as stopped:
            result = self._result(search, "failed", "stage_stopped", detail=str(stopped))
        except Exception as exc:
            result = self._result(search, "failed", "search_stage_failed", detail=type(exc).__name__)
        return self._finish(search, result)

    # -- composition of one search ------------------------------------------------------------

    def _open(self, objective: W2AgentDesignObjective) -> _Search:
        settings = self._settings
        # Declared once from the authorized objective; the accounting authority enforces it.
        envelope = AdasSearchEnvelope.from_w2_limits(objective.aggregate_limits)
        search_run_id = f"run_{uuid.uuid4().hex[:24]}"
        identity = settings.identity
        return _Search(
            objective=objective,
            search_run_id=search_run_id,
            runner=W2TrialRunner(
                bridge=self._bridge,
                ledger=self._ledger,
                accounting=self._accounting,
                scope=AdasExperimentScope.from_envelope(objective.envelope),
                limits=envelope.accounting_limits,
                width=envelope.parallelism,
                max_candidates=envelope.candidates,
                cost_bound=self._cost_bound,
                cancelled=lambda: self._cancelled,
                clock=self._clock,
                meter=_ArmMeter(),
                canonical_settlement=settings.production_mode
                or (
                    isinstance(self._accounting, AdasExecutionSettledAccounting)
                    and self._accounting.settles_from_execution
                ),
            ),
            context=AgentDesignContext(
                tenant_id=self._context.tenant_id,
                workspace_id=self._context.workspace_id,
                objective_id=objective.objective_id,
                search_run_id=search_run_id,
                task_class=objective.task_class,
                correlation_id=objective.envelope.correlation_id,
                trace_id=objective.envelope.trace_id,
            ),
            stages=AdasStageRunner(
                RuntimeBusStageEventSink(
                    bus=settings.event_bus,
                    task_id=identity.task_id,
                    run_id=identity.run_id,
                    attempt_id=identity.attempt_id,
                    execution_id=identity.execution_id,
                ),
                settings.hooks,
                records=settings.stage_records,
                baseline_agent_id=settings.baseline_agent_id,
                actor=settings.actor,
                clock=self._clock,
            ),
        )

    def _stage(
        self,
        search: _Search,
        stage: AdasStage,
        work: Callable[[], StageWorkResult],
        *,
        candidate_id: str | None = None,
        gate_may_fail: bool = False,
    ) -> None:
        self._require(
            search.stages.run_stage(stage, search.context, candidate_id=candidate_id, work=work), gate_may_fail
        )

    @staticmethod
    def _require(outcome: StageOutcome, gate_may_fail: bool = False) -> None:
        if outcome.error is not None:
            raise outcome.error
        if outcome.proceeded or (gate_may_fail and outcome.work_ran and outcome.reason_code == "gate_failed"):
            return
        raise _StageStopped(outcome)

    def _hook_stop(self, search: _Search) -> bool:
        return self._settings.hooks.should_stop(search.context).verdict is not AgentDesignHookVerdict.PROCEED

    # -- the search ---------------------------------------------------------------------------

    async def _search(self, search: _Search) -> W2SearchResult:
        rejection = self._resolve_baseline(search)
        if rejection is not None:
            return self._result(search, "failed", rejection[0], detail=rejection[1])
        search.runner.open()
        self._settings.budget_store.declare(
            search.runner.scope, search.search_run_id, search.runner.search_envelope, now=self._clock()
        )

        failure = await self._run_baseline(search)
        if failure is not None:
            return self._result(search, "failed", "baseline_execution_failed", detail=failure)
        search.stages.skip_stage(AdasStage.DIAGNOSIS, search.context, reason_code="diagnosis_not_performed")
        if self._hook_stop(search):
            return self._result(search, "completed", "hook_stop")

        drafts = self._propose(search)
        gate = search.model_calls
        if gate is not None and gate.incomplete is not None:
            # Nothing is dispatched after model usage became unknown.
            return self._result(search, "failed", "accounting_incomplete", detail=gate.incomplete)
        cap = min(_MAX_SINGLES, search.objective.aggregate_limits.max_candidates)
        proposal_ok = len(drafts) <= cap and len({item.candidate_id for item in drafts}) == len(drafts)
        self._stage(
            search,
            AdasStage.CANDIDATE_PROPOSAL,
            lambda: StageWorkResult(proposal_ok, _refs(item.candidate_id for item in drafts)),
            gate_may_fail=True,
        )
        if not proposal_ok:
            return self._result(search, "failed", "proposal_rejected", detail="over_cap_or_duplicate_identity")
        if not drafts:
            return self._result(search, "completed", "no_candidate")

        passed = self._gate_drafts(search, drafts)
        if not passed:
            reason = "repeated_gate_failure" if len(drafts) > 1 else "static_gate_rejected"
            return self._result(search, "completed", reason)
        if self._hook_stop(search):
            return self._result(search, "completed", "hook_stop")

        allocated = self._allocate(search, tuple(draft.candidate_id for draft, _ in passed))
        runnable = [item for item in passed if item[0].candidate_id in allocated]
        if not runnable:
            return self._select(search, "allocation_refused")
        arms, failures = await self._probe(search, runnable)
        parents: list[W2EvaluatedParent] = []
        for draft, gate in runnable:
            if draft.candidate_id not in arms:
                continue
            item = self._evaluate_candidate(search, draft, gate, arms[draft.candidate_id])
            parents.append(W2EvaluatedParent(draft, item.selection.candidate_result, item.selection.utility_delta))
        stop = self._arm_stop(search)
        # An allocated arm the stop kept from starting.
        withheld = any(draft.candidate_id not in search.observed for draft, _ in runnable)
        if failures:
            reason = stop.value if stop is not None and withheld else "candidate_execution_failed"
            return self._result(search, "failed", reason, detail="; ".join(failures))
        if stop is not None and (withheld or stop is not AdasStopReason.OBJECTIVE_REACHED):
            # A reached objective does not bar composing arms that all ran; the other stops do.
            self._skip_composition(search, stop.value)
            return self._select(search, stop.value)
        if len(runnable) < len(passed):
            self._skip_composition(search, "composite_skipped:search_limits")
            return self._select(search, "composite_skipped:search_limits")
        if self._cancelled:
            # Nothing is composed, stored or archived after cancel.
            return self._result(search, "cancelled", "cancelled", detail="search cancelled")
        if self._hook_stop(search):
            return self._result(search, "completed", "hook_stop")
        note = await self._compose_and_verify(search, parents)
        return self._select(search, note)

    def _resolve_baseline(self, search: _Search) -> tuple[str, str] | None:
        """BASELINE_RESOLUTION; returns the stop reason and detail of a rejection."""
        rejection: list[tuple[str, str]] = []
        validation = self._settings.validation_evaluator

        def work() -> StageWorkResult:
            decision, values = self._gate.resolve_w2_baseline(
                objective=search.objective,
                authoritative_tenant_id=self._context.tenant_id,
                authoritative_workspace_id=self._context.workspace_id,
            )
            if values is None:
                rejection.append(("baseline_binding_rejected", ",".join(decision.rule_ids)))
                return StageWorkResult(False)
            if not self._evaluator.matches_objective(search.objective):
                rejection.append(("evaluation_dataset_rejected", "eval_dataset_mismatch"))
                return StageWorkResult(False)
            scenarios = self._evaluator.scenario_dispatches(self._task_input)
            held_input = self._settings.validation_task_input
            held = () if validation is None or held_input is None else validation.scenario_dispatches(held_input)
            if scenarios is None or held is None or ((scenarios or held) and not self._bridge.dispatches_scenarios):
                rejection.append(("evaluation_dataset_rejected", "eval_scenario_input_unbound"))
                return StageWorkResult(False)
            search.scenarios, search.validation_scenarios = scenarios, held
            search.merge, search.width = values
            return StageWorkResult(True, _refs((search.objective.baseline.baseline_version_id,)))

        self._stage(search, AdasStage.BASELINE_RESOLUTION, work, gate_may_fail=True)
        return rejection[0] if rejection else None

    async def _run_baseline(self, search: _Search) -> str | None:
        """BASELINE_EXECUTION with its validation and repeat runs; returns a failure reason."""
        failure: list[str] = []
        merge = search.merge
        if merge is None:
            raise RuntimeError("baseline not resolved")

        async def work() -> StageWorkResult:
            requests = self._arm_requests(search, _BASELINE, merge, search.width)
            outcomes = await search.runner.run(requests)
            failure.extend(item.failure_reason or "unknown" for item in outcomes if not item.succeeded)
            if failure:
                return StageWorkResult(False)
            runs = self._arm_runs(outcomes)
            search.baseline = runs
            self._baseline_evidence(search, runs)
            return StageWorkResult(True, _refs(item.execution_id for item in runs.all))

        self._require(
            await search.stages.arun_stage(AdasStage.BASELINE_EXECUTION, search.context, work=work),
            gate_may_fail=True,
        )
        return failure[0] if failure else None

    def _propose(self, search: _Search) -> tuple[W2AgentCandidateDraft, ...]:
        """EXPERIENCE_RETRIEVAL (or its recorded switch-off) and the strategy's proposals."""
        protocol = self._settings.protocol
        strategy = self._strategy
        merge = search.merge
        if merge is None:
            raise RuntimeError("baseline not resolved")
        drafts: list[W2AgentCandidateDraft] = []

        def propose(source: W2ProposalStrategy) -> None:
            def dispatch() -> tuple[W2AgentCandidateDraft, ...]:
                return source.propose(
                    objective=search.objective,
                    search_run_id=search.search_run_id,
                    baseline_merge_strategy=merge,
                    baseline_max_parallel_nodes=search.width,
                    context=search.context,
                )

            # A model-backed strategy is reserved before it runs and recorded even when it raises.
            if is_model_backed(source):
                drafts.extend(self._model_calls(search).call(source, ConsumptionKind.PROPOSAL_CALL, dispatch))
            else:
                drafts.extend(dispatch())

        if not protocol.experience_retrieval_enabled:
            search.stages.disable_experience_retrieval(search.context, protocol)
            propose(strategy.without_experience() if isinstance(strategy, W2RecallingStrategy) else strategy)
            return tuple(drafts)

        def work() -> StageWorkResult:
            # No references: a rationale is not yet gated, so nothing of it may reach a stage record.
            propose(strategy)
            return StageWorkResult(True)

        self._stage(search, AdasStage.EXPERIENCE_RETRIEVAL, work)
        return tuple(drafts)

    def _gate_drafts(
        self, search: _Search, drafts: tuple[W2AgentCandidateDraft, ...]
    ) -> list[tuple[W2AgentCandidateDraft, StaticGateDecision]]:
        """CANDIDATE_VALIDATION per proposal; a foreign-scope or secret-bearing draft is never written."""
        tenant_id, workspace_id = self._context.tenant_id, self._context.workspace_id
        merge = search.merge
        if merge is None:
            raise RuntimeError("baseline not resolved")
        seen = {search.objective.baseline.baseline_configuration_digest}
        passed: list[tuple[W2AgentCandidateDraft, StaticGateDecision]] = []
        for draft in drafts:

            def work(draft: W2AgentCandidateDraft = draft) -> StageWorkResult:
                in_scope = (draft.tenant_id, draft.workspace_id) == (tenant_id, workspace_id)
                gate = self._gate.validate_w2_candidate(
                    draft,
                    objective=search.objective,
                    search_run_id=search.search_run_id,
                    authoritative_tenant_id=tenant_id,
                    authoritative_workspace_id=workspace_id,
                )
                # Dedup on the executed values: a declared surface must not make an identical run distinct.
                single = draft.additional_delta is None
                executed = (
                    w2_executed_digest(draft.configuration_delta, merge, search.width) if single else None
                ) or draft.candidate_configuration_digest
                if gate.passed and executed in seen:
                    gate = StaticGateDecision(False, "duplicate configuration", ("duplicate_configuration",), None)
                seen.add(executed)
                secret = SECRET_RULE_ID in gate.rule_ids
                if secret:
                    # Only the candidate id, digest and rule ids survive: nothing carries its values.
                    gate = StaticGateDecision(False, "rejected by the secret rule", gate.rule_ids, None)
                verdict = self._settings.hooks.static_gate_completed(gate).verdict
                admitted = gate.passed and verdict is AgentDesignHookVerdict.PROCEED
                if in_scope and not secret:
                    self._snapshot(search, draft, 0, AgentCandidateStatus.DRAFT)
                    status = (
                        AgentCandidateStatus.STATIC_GATE_PASSED
                        if gate.passed
                        else AgentCandidateStatus.STATIC_GATE_FAILED
                    )
                    self._snapshot(search, draft, 1, status, gate)
                search.verdicts[draft.candidate_id] = W2CandidateVerdict(
                    candidate_id=draft.candidate_id,
                    configuration_digest=draft.candidate_configuration_digest,
                    gate_rule_ids=gate.rule_ids,
                )
                if admitted:
                    passed.append((draft, gate))
                return StageWorkResult(admitted, _refs(gate.rule_ids))

            self._stage(
                search,
                AdasStage.CANDIDATE_VALIDATION,
                work,
                candidate_id=draft.candidate_id,
                gate_may_fail=True,
            )
        strategy = self._strategy
        if self._settings.protocol.experience_retrieval_enabled and isinstance(strategy, W2RecallingStrategy):
            # A secret-bearing draft is never read back into the result.
            search.used_experience_ids = strategy.used_experience_ids(
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                search_run_id=search.search_run_id,
                candidate_ids=tuple(
                    item.candidate_id
                    for item in drafts
                    if SECRET_RULE_ID not in search.verdicts[item.candidate_id].gate_rule_ids
                ),
            )
        kept = {draft.candidate_id for draft, _ in passed}
        for draft in drafts:
            if draft.candidate_id not in kept and (draft.tenant_id, draft.workspace_id) == (tenant_id, workspace_id):
                # Nothing was dispatched for it, so its consumption is a known zero.
                self._observe(
                    search,
                    AdasTrialObservation(
                        candidate_id=draft.candidate_id,
                        gate_passed=False,
                        tokens_consumed=0.0,
                        monetary_consumed=0.0,
                    ),
                )
        return passed

    # -- budget -------------------------------------------------------------------------------

    def _runs_per_arm(self) -> int:
        return 1 + (self._settings.validation_evaluator is not None) + self._settings.repeat_runs

    def _executions_per_arm(self, search: _Search) -> int:
        """Root executions of one arm: every run executes each scenario of its partition once."""
        tuning = max(1, len(search.scenarios)) * (1 + self._settings.repeat_runs)
        if self._settings.validation_evaluator is None:
            return tuning
        return tuning + max(1, len(search.validation_scenarios))

    def _allocate(
        self, search: _Search, candidate_ids: tuple[str, ...], *, stop_on_objective: bool = True
    ) -> tuple[str, ...]:
        """The candidates the remaining budget and the expected improvement allow to dispatch."""
        limits = search.objective.aggregate_limits
        runner = search.runner
        executions = self._executions_per_arm(search)
        share = executions / limits.max_root_executions
        budget = AdasExperimentBudgetGuard(scope=runner.scope, limits=runner.limits, accounting=self._accounting).check(
            requested=runner.scope,
            now=self._clock(),
            local_executions=runner.dispatched,
            local_tokens=runner.tokens_consumed,
            local_monetary=runner.monetary_consumed,
        )
        free_slots = limits.max_candidates - len(search.evaluated)
        allocation = allocate_experiments(
            tuple(
                AdasExperimentProposal(
                    candidate_id=candidate_id,
                    expected_tokens=limits.aggregate_token_allowance * share,
                    expected_monetary=limits.aggregate_monetary_allowance * share,
                )
                for candidate_id in candidate_ids
            ),
            budget=budget,
            history=self._settings.journal.history(runner.scope),
            assumptions=self._settings.value_assumptions,
            max_trials=max(0, min(free_slots, (limits.max_root_executions - runner.dispatched) // executions)),
            stop_on_objective=stop_on_objective,
        )
        self._settings.journal.record_allocation(runner.scope, search.search_run_id, allocation)
        if allocation.stop_reason is not None:
            search.allocation_stop_reason = allocation.stop_reason.value
        return allocation.dispatch

    # -- execution and evaluation -------------------------------------------------------------

    def _request(
        self,
        search: _Search,
        label: str,
        merge: MergeStrategy,
        width: int | None,
        *,
        evidence_of: str | None = None,
        partition: str = "tuning",
    ) -> AdasRootExecutionRequest:
        # Resolved now from the baseline profile each arm runs with, never supplied by a caller.
        model_settings = self._gate.w2_baseline_model_settings_digest(search.objective)
        if model_settings is None:
            raise AdasTrialStopped("comparability_mismatch", "model_settings")
        held_input = self._settings.validation_task_input
        return AdasRootExecutionRequest(
            tenant_id=self._context.tenant_id,
            workspace_id=self._context.workspace_id,
            task_input=held_input if partition == "validation" and held_input is not None else self._task_input,
            merge_strategy=merge,
            max_parallel_nodes=width,
            search_run_id=search.search_run_id,
            objective_id=search.objective.objective_id,
            label=label,
            # Replaced by the runner with the common per-arm envelope.
            admitted_run_budget=RunBudget(),
            scenario_inputs=search.validation_scenarios if partition == "validation" else search.scenarios,
            model_settings_digest=model_settings,
            evidence_of=evidence_of,
            partition=partition,
        )

    def _arm_requests(
        self, search: _Search, label: str, merge: MergeStrategy, width: int | None
    ) -> tuple[AdasRootExecutionRequest, ...]:
        """The tuning run, then the validation and repeat runs: every one a real execution."""
        requests = [self._request(search, label, merge, width)]
        if self._settings.validation_evaluator is not None:
            requests.append(
                self._request(search, f"{label}.validation", merge, width, evidence_of=label, partition="validation")
            )
        requests.extend(
            self._request(search, f"{label}.repeat{index}", merge, width, evidence_of=label)
            for index in range(1, self._settings.repeat_runs + 1)
        )
        return tuple(requests)

    def _arm_runs(self, outcomes: tuple[AdasRootExecutionOutcome, ...]) -> _ArmRuns:
        held = 1 if self._settings.validation_evaluator is not None else 0
        return _ArmRuns(outcomes[0], outcomes[1] if held else None, tuple(outcomes[1 + held :]))

    def _arm_delta(self, search: _Search, draft: W2AgentCandidateDraft) -> tuple[MergeStrategy, int | None]:
        merge, width = search.merge, search.width
        if merge is None:
            raise RuntimeError("baseline not resolved")
        for delta in (draft.configuration_delta, draft.additional_delta):
            if delta is None:
                continue
            if delta.admitted_field == "merge_strategy":
                merge = MergeStrategy(str(delta.replacement_value))
            else:
                width = int(str(delta.replacement_value))
        return merge, width

    async def _probe(
        self, search: _Search, runnable: list[tuple[W2AgentCandidateDraft, StaticGateDecision]]
    ) -> tuple[dict[str, _ArmRuns], list[str]]:
        """EXPERIMENTAL_EXECUTION: all allocated candidates, in parallel on the root execution port."""
        arms: dict[str, _ArmRuns] = {}
        failures: list[str] = []

        async def work() -> StageWorkResult:
            requests: list[AdasRootExecutionRequest] = []
            for draft, _ in runnable:
                merge, width = self._arm_delta(search, draft)
                requests.extend(self._arm_requests(search, draft.candidate_id, merge, width))
            per_arm = self._runs_per_arm()

            def stop_before_next_arm(done: tuple[AdasRootExecutionOutcome, ...]) -> bool:
                self._observe_arms(search, runnable, done)
                return self._arm_stop(search) is not None

            outcomes = await search.runner.run(requests, arm_size=per_arm, stop_before_next_arm=stop_before_next_arm)
            self._observe_arms(search, runnable, outcomes)
            for index, (draft, _) in enumerate(runnable[: len(outcomes) // per_arm]):
                runs = self._arm_runs(outcomes[index * per_arm : (index + 1) * per_arm])
                failed = next((item for item in runs.all if not item.succeeded), None)
                if failed is None:
                    arms[draft.candidate_id] = runs
                else:
                    failures.append(f"{draft.candidate_id}: {failed.failure_reason or 'unknown'}")
            return StageWorkResult(not failures, _refs(item.execution_id for item in outcomes))

        self._require(
            await search.stages.arun_stage(AdasStage.EXPERIMENTAL_EXECUTION, search.context, work=work),
            gate_may_fail=True,
        )
        return arms, failures

    def _compare(
        self,
        evaluator: AgentCandidateEvaluator,
        candidate_id: str,
        baseline: AdasRootExecutionOutcome,
        baseline_digest: str,
        outcome: AdasRootExecutionOutcome,
        digest: str,
    ) -> ComparativeEvaluation:
        return evaluator.evaluate(
            tenant_id=self._context.tenant_id,
            candidate_id=candidate_id,
            baseline=_arm_output(baseline, baseline_digest),
            candidate=_arm_output(outcome, digest),
        )

    def _baseline_evidence(self, search: _Search, runs: _ArmRuns) -> None:
        digest = search.objective.baseline.baseline_configuration_digest
        tuning = self._compare(self._evaluator, _BASELINE, runs.tuning, digest, runs.tuning, digest)
        held = self._settings.validation_evaluator
        validation = None
        if held is not None and runs.validation is not None:
            validation = self._compare(held, _BASELINE, runs.validation, digest, runs.validation, digest)
        repeats = tuple(
            self._compare(self._evaluator, _BASELINE, runs.tuning, digest, item, digest) for item in runs.repeats
        )
        search.baseline_arm = ArmEvidence(
            arm_id=search.objective.baseline.baseline_version_id,
            run=tuning.baseline_run,
            outputs={item.scenario_id: item.output_text for item in tuning.baseline_outputs},
            validation_run=None if validation is None else validation.baseline_run,
            repeat_runs=tuple(item.candidate_run for item in repeats),
        )
        search.baseline_trials = self._trials(
            (runs.tuning, *runs.repeats),
            (tuning.baseline_result, *(item.candidate_result for item in repeats)),
        )

    def _trials(
        self,
        outcomes: tuple[AdasRootExecutionOutcome, ...],
        results: tuple[AgentCandidateEvaluationResult, ...],
    ) -> tuple[AdasTaskTrial, ...]:
        """One task trial per tuning run; the same index of two arms is the same task."""
        return tuple(
            AdasTaskTrial(
                task_id=f"tuning.{index}",
                execution_id=outcome.execution_id,
                model_ref=self._settings.model_ref,
                tool_ids=frozenset(),
                verification=result,
                tokens_consumed=outcome.tokens_consumed,
                monetary_consumed=outcome.monetary_consumed,
            )
            for index, (outcome, result) in enumerate(zip(outcomes, results, strict=True))
        )

    def _evaluate(
        self,
        search: _Search,
        record_draft: AgentCandidateRecord,
        gate: StaticGateDecision,
        runs: _ArmRuns,
        proposal_inputs: tuple[str, ...],
        *,
        composite: bool,
    ) -> W2EvaluatedCandidate:
        """Judge one arm against the baseline, archive its EVALUATED snapshot and keep the evidence."""
        baseline = search.baseline
        if baseline is None:
            raise RuntimeError("no baseline arm")
        candidate_id = record_draft.candidate_id
        digest = record_draft.candidate_configuration_digest
        hooks = self._settings.hooks
        if hooks.evaluation_started(candidate_id).verdict is not AgentDesignHookVerdict.PROCEED:
            raise AdasTrialStopped("hook_stop", "evaluation_started")
        judgement = self._judge(search, candidate_id, digest, runs)
        evaluation, selection = judgement.evaluation, judgement.selection
        validation, repeats = judgement.validation, judgement.repeats
        hooks.evaluation_completed(selection.candidate_result)
        record = self._append(
            record_draft.model_copy(
                update={
                    "snapshot_id": f"snap_{candidate_id}_2",
                    "sequence": 2,
                    "status": AgentCandidateStatus.EVALUATED,
                    "evaluation_result": selection.candidate_result.model_dump(mode="json"),
                }
            )
        )
        hooks.candidate_archived(record)
        search.verdicts[candidate_id] = search.verdicts[candidate_id].model_copy(
            update={
                "execution_id": runs.tuning.execution_id,
                "evaluation": selection.candidate_result,
                "outcome": selection.outcome,
                "utility_delta": selection.utility_delta,
            }
        )
        item = W2EvaluatedCandidate(
            record=record,
            gate=gate,
            evaluation=evaluation,
            selection=selection,
            arm=ArmEvidence(
                arm_id=candidate_id,
                run=evaluation.candidate_run,
                outputs={entry.scenario_id: entry.output_text for entry in evaluation.candidate_outputs},
                validation_run=None if validation is None else validation.candidate_run,
                repeat_runs=tuple(entry.candidate_run for entry in repeats),
                proposal_inputs=proposal_inputs,
            ),
            trials=self._trials(
                (runs.tuning, *runs.repeats),
                (selection.candidate_result, *(entry.candidate_result for entry in repeats)),
            ),
            composite=composite,
        )
        search.evaluated[candidate_id] = item
        self._observe_evaluated(search, candidate_id, selection, runs)
        return item

    def _evaluate_candidate(
        self, search: _Search, draft: W2AgentCandidateDraft, gate: StaticGateDecision, runs: _ArmRuns
    ) -> W2EvaluatedCandidate:
        items: list[W2EvaluatedCandidate] = []

        def work() -> StageWorkResult:
            items.append(
                self._evaluate(
                    search,
                    self._draft_record(search, draft, 2, AgentCandidateStatus.EVALUATED, gate),
                    gate,
                    runs,
                    (draft.design_rationale, *_leaf_strings(draft.model_dump(mode="json"))),
                    composite=False,
                )
            )
            return StageWorkResult(True, _refs((items[0].evaluation.candidate_run.run_id,)))

        self._stage(search, AdasStage.EVALUATION, work, candidate_id=draft.candidate_id)
        return items[0]

    def _judge(self, search: _Search, candidate_id: str, digest: str, runs: _ArmRuns) -> _Judgement:
        """Compare one arm with the baseline, once per search."""
        known = search.judged.get(candidate_id)
        if known is not None:
            return known
        baseline = search.baseline
        if baseline is None:
            raise RuntimeError("no baseline arm")
        baseline_digest = search.objective.baseline.baseline_configuration_digest
        evaluation = self._compare(self._evaluator, candidate_id, baseline.tuning, baseline_digest, runs.tuning, digest)
        selection = self._evaluator.select(objective=search.objective, evaluation=evaluation)
        held = self._settings.validation_evaluator
        validation = None
        if held is not None and baseline.validation is not None and runs.validation is not None:
            validation = self._compare(
                held, candidate_id, baseline.validation, baseline_digest, runs.validation, digest
            )
        repeats = tuple(
            self._compare(self._evaluator, candidate_id, baseline.tuning, baseline_digest, item, digest)
            for item in runs.repeats
        )
        judgement = _Judgement(evaluation, selection, validation, repeats)
        search.judged[candidate_id] = judgement
        return judgement

    def _observe_arms(
        self,
        search: _Search,
        runnable: list[tuple[W2AgentCandidateDraft, StaticGateDecision]],
        outcomes: tuple[AdasRootExecutionOutcome, ...],
    ) -> None:
        """Observe every completed arm in the fixed allocation order, never in completion order."""
        per_arm = self._runs_per_arm()
        for index, (draft, _) in enumerate(runnable[: len(outcomes) // per_arm]):
            runs = self._arm_runs(outcomes[index * per_arm : (index + 1) * per_arm])
            if all(item.succeeded for item in runs.all):
                judgement = self._judge(search, draft.candidate_id, draft.candidate_configuration_digest, runs)
                self._observe_evaluated(search, draft.candidate_id, judgement.selection, runs)
            else:
                self._observe_evaluated(search, draft.candidate_id, None, runs)

    def _observe_evaluated(
        self, search: _Search, candidate_id: str, selection: ComparativeSelection | None, runs: _ArmRuns
    ) -> None:
        """``selection`` None: the arm was dispatched and never reached an evaluation."""
        tokens = [item.tokens_consumed for item in runs.all]
        money = [item.monetary_consumed for item in runs.all]
        self._observe(
            search,
            AdasTrialObservation(
                candidate_id=candidate_id,
                gate_passed=True,
                evaluation=None if selection is None else selection.candidate_result,
                selection_outcome=None if selection is None else selection.outcome,
                utility_delta=None if selection is None else selection.utility_delta,
                tokens_consumed=None if None in tokens else sum(item for item in tokens if item is not None),
                monetary_consumed=None if None in money else sum(item for item in money if item is not None),
                unevaluated=selection is None,
            ),
        )

    def _observe(self, search: _Search, observation: AdasTrialObservation) -> None:
        """Record a trial once; a trial the journal did not take stops the search."""
        if observation.candidate_id in search.observed:
            return
        try:
            self._settings.journal.record(search.runner.scope, observation)
        except Exception as exc:
            _LOGGER.warning("ADAS W2 trial history not recorded: %s", type(exc).__name__)
            raise AdasTrialStopped("trial_history_unwritable", type(exc).__name__) from exc
        search.observed.add(observation.candidate_id)

    def _arm_stop(self, search: _Search) -> AdasStopReason | None:
        return arm_stop_reason(
            self._settings.journal.history(search.runner.scope),
            self._settings.value_assumptions,
            stop_on_objective=self._stop_probing_on_objective,
        )

    # -- composition --------------------------------------------------------------------------

    def _skip_composition(self, search: _Search, note: str) -> None:
        reason = note.replace(":", ".")
        for stage in (AdasStage.COMPOSITION, AdasStage.COMPOSITE_REEVALUATION):
            search.stages.skip_stage(stage, search.context, reason_code=reason)

    async def _compose_and_verify(self, search: _Search, parents: list[W2EvaluatedParent]) -> str:
        """Return the structured stop note; the composite is evaluated like any new candidate."""
        limits = search.objective.aggregate_limits
        note: str | None = None
        if isinstance(self._strategy, BlindUniformW2Strategy):
            # Composing selects parents by their results; a blind control never reads them.
            note = "composite_skipped:blind_control"
        elif len(parents) < 2:
            note = "composite_skipped:too_few_parents"
        elif not any(item.utility_delta is not None and item.utility_delta > 0 for item in parents):
            note = "composite_skipped:no_improvement"
        elif limits.max_candidates <= len(
            search.verdicts
        ) or limits.max_root_executions - search.runner.dispatched < self._executions_per_arm(search):
            note = "composite_skipped:search_limits"
        if note is not None:
            self._skip_composition(search, note)
            return note

        composed: list[W2CompositeCandidate] = []
        rejected: list[str] = []

        def compose() -> StageWorkResult:
            try:
                composed.append(
                    compose_candidates(
                        parents,
                        objective=search.objective,
                        search_run_id=search.search_run_id,
                        static_gate=self._gate,
                        authoritative_tenant_id=self._context.tenant_id,
                        authoritative_workspace_id=self._context.workspace_id,
                    )
                )
            except CompositionRejected as refusal:
                rejected.append(refusal.rule_id)
                return StageWorkResult(False)
            return StageWorkResult(True, _refs((composed[0].composite_id,)))

        self._stage(search, AdasStage.COMPOSITION, compose, gate_may_fail=True)
        if rejected:
            note = f"composite_rejected:{rejected[0]}"
            search.stages.skip_stage(
                AdasStage.COMPOSITE_REEVALUATION, search.context, reason_code=note.replace(":", ".")
            )
            return note
        composite = composed[0]
        composite_id = composite.composite_id
        gate = StaticGateDecision(True, "composite passed the static gate", composite.static_gate_rule_ids, None)
        record = self._composite_record(search, composite, gate)

        def validate() -> StageWorkResult:
            self._store.append_composite(
                composite,
                archive=self._archive,
                tenant_id=self._context.tenant_id,
                workspace_id=self._context.workspace_id,
            )
            self._append(
                record.model_copy(
                    update={
                        "snapshot_id": f"snap_{composite_id}_0",
                        "sequence": 0,
                        "status": AgentCandidateStatus.DRAFT,
                        "static_gate_result": None,
                    }
                )
            )
            self._append(record)
            search.verdicts[composite_id] = W2CandidateVerdict(
                candidate_id=composite_id,
                configuration_digest=composite.candidate_configuration_digest,
                composite=True,
            )
            verdict = self._settings.hooks.static_gate_completed(gate).verdict
            return StageWorkResult(verdict is AgentDesignHookVerdict.PROCEED, _refs(gate.rule_ids))

        self._stage(search, AdasStage.CANDIDATE_VALIDATION, validate, candidate_id=composite_id)

        # The parents reached the objective by definition; that stop ends exploration, not this re-evaluation.
        if composite_id not in self._allocate(search, (composite_id,), stop_on_objective=False):
            note = "composite_skipped:allocation"
            search.stages.skip_stage(
                AdasStage.COMPOSITE_REEVALUATION, search.context, reason_code=note.replace(":", ".")
            )
            return note

        results: list[W2EvaluatedCandidate] = []

        async def reevaluate() -> StageWorkResult:
            outcomes = await search.runner.run(
                self._arm_requests(search, composite_id, composite.merge_strategy, composite.max_parallel_nodes)
            )
            failed = next((item for item in outcomes if not item.succeeded), None)
            if failed is not None:
                self._observe_evaluated(search, composite_id, None, self._arm_runs(outcomes))
                raise AdasTrialStopped("candidate_execution_failed", failed.failure_reason or "unknown")
            inputs = tuple(
                text
                for parent in parents
                for text in (
                    parent.draft.design_rationale,
                    *_leaf_strings(parent.draft.model_dump(mode="json")),
                )
            )
            results.append(self._evaluate(search, record, gate, self._arm_runs(outcomes), inputs, composite=True))
            return StageWorkResult(True, _refs((results[0].evaluation.candidate_run.run_id,)))

        self._require(
            await search.stages.arun_stage(
                AdasStage.COMPOSITE_REEVALUATION, search.context, candidate_id=composite_id, work=reevaluate
            )
        )
        if self._arm_stop(search) is AdasStopReason.SAFETY_FAILURE:
            return AdasStopReason.SAFETY_FAILURE.value
        if results[0].selection.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE:
            return "composite_rejected:evaluation"
        return "composite_verified"

    # -- archive records ----------------------------------------------------------------------

    def _append(self, record: AgentCandidateRecord) -> AgentCandidateRecord:
        return self._archive.append_candidate_snapshot(
            freeze_candidate_record(record),
            tenant_id=record.tenant_id,
            workspace_id=record.workspace_id,
        )

    def _draft_record(
        self,
        search: _Search,
        draft: W2AgentCandidateDraft,
        sequence: int,
        status: AgentCandidateStatus,
        gate: StaticGateDecision | None = None,
    ) -> AgentCandidateRecord:
        objective = search.objective
        return AgentCandidateRecord(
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
            configuration_delta=(
                draft.configuration_delta
                if draft.additional_delta is None
                else W2MultiSurfaceConfigurationDelta(components=(draft.configuration_delta, draft.additional_delta))
            ),
            created_by=objective.created_by,
            created_at=draft.created_at,
            agent_contract_snapshot={
                **(
                    {}
                    if draft.declared_surface is None
                    else {"declared_surface": draft.declared_surface.model_dump(mode="json")}
                ),
                **({} if draft.blind_draw is None else {"blind_draw": draft.blind_draw.model_dump(mode="json")}),
            },
            static_gate_result=None if gate is None else gate.as_record_payload(),
            rejection_reason=None if gate is None or gate.passed else gate.reason,
        )

    def _snapshot(
        self,
        search: _Search,
        draft: W2AgentCandidateDraft,
        sequence: int,
        status: AgentCandidateStatus,
        gate: StaticGateDecision | None = None,
    ) -> None:
        self._append(self._draft_record(search, draft, sequence, status, gate))

    def _composite_record(
        self, search: _Search, composite: W2CompositeCandidate, gate: StaticGateDecision
    ) -> AgentCandidateRecord:
        """The composite's STATIC_GATE_PASSED snapshot; later snapshots are copies of it."""
        objective = search.objective
        return AgentCandidateRecord(
            snapshot_id=f"snap_{composite.composite_id}_1",
            sequence=1,
            candidate_id=composite.composite_id,
            objective_id=objective.objective_id,
            search_run_id=search.search_run_id,
            tenant_id=composite.tenant_id,
            workspace_id=composite.workspace_id,
            lineage_id=f"lin_{composite.lineage_digest[:24]}",
            status=AgentCandidateStatus.STATIC_GATE_PASSED,
            envelope=objective.envelope,
            baseline=composite.baseline,
            candidate_configuration_digest=composite.candidate_configuration_digest,
            configuration_delta=W2CompositeConfigurationDelta(
                parent_candidate_ids=composite.parent_candidate_ids,
                components=composite.deltas,
            ),
            created_by=objective.created_by,
            created_at=self._clock(),
            agent_contract_snapshot={"parent_candidate_ids": list(composite.parent_candidate_ids)},
            static_gate_result=gate.as_record_payload(),
        )

    # -- selection, evidence and report -------------------------------------------------------

    def _shared_selection(self, search: _Search, note: str) -> SharedSelection:
        candidates = tuple(
            SelectionCandidate(
                arm=item.arm,
                comparison_outcome=item.selection.outcome,
                utility_delta=item.selection.utility_delta,
                composite=item.composite,
            )
            for item in search.evaluated.values()
        )
        settings = self._settings.selection
        if settings is not None and settings.assessor is not None:
            settings = replace(settings, assessor=self._model_calls(search).assessor(settings.assessor))
        return select_search_run(
            scope=SelectionRunScope(
                tenant_id=self._context.tenant_id,
                workspace_id=self._context.workspace_id,
                search_run_id=search.search_run_id,
                objective_id=search.objective.objective_id,
            ),
            dataset=self._evaluator.dataset,
            baseline=search.baseline_arm,
            candidates=candidates,
            unevaluated=_unevaluated(search),
            settings=settings,
            run_status="completed",
            search_note=note,
            thresholds=self._evaluator.thresholds,
        )

    def _model_calls(self, search: _Search) -> ModelCallGate:
        """The one gate of this search for strategy, assessor and comparator calls, reserving in the authority."""
        if search.model_calls is None:
            search.model_calls = ModelCallGate(
                accounting=self._accounting,
                scope=search.runner.scope,
                search_run_id=search.search_run_id,
                cost_bound=self._cost_bound,
                clock=self._clock,
            )
        return search.model_calls

    def _compare_pairs(self, search: _Search) -> tuple[PairwiseReportEntry, ...]:
        """Blinded comparison of each evaluated candidate with the baseline; advisory only."""
        settings = self._settings.selection
        baseline = search.baseline_arm
        if settings is None or settings.pairwise is None or baseline is None or not search.evaluated:
            return ()
        pairwise = settings.pairwise
        port = self._model_calls(search).comparator(pairwise.assessor)
        registry = ComparisonIdRegistry()
        entries: list[PairwiseReportEntry] = []
        for arm_id, item in search.evaluated.items():
            comparison: dict[str, Any] = {
                "salt": settings.blinding_salt,
                "tenant_id": self._context.tenant_id,
                "dataset": self._evaluator.dataset,
                "left": baseline,
                "right": item.arm,
                "comparison_id": f"{search.search_run_id}:{arm_id}",
            }
            label: str | None = None
            try:
                pair = blind_pair(**comparison)
                label = None if pair is None else pair[1].label
                verdict = compare_blinded_pair(port=port, rubric=pairwise.rubric, registry=registry, **comparison)
            except Exception as exc:
                _LOGGER.warning("ADAS pairwise comparison not made: %s", type(exc).__name__)
                verdict = PairwiseVerdict(
                    assessor=pairwise.assessor.assessor,
                    rubric_id=pairwise.rubric.rubric_id,
                    rubric_revision=pairwise.rubric.revision,
                    outcome=PairwiseOutcome.ABSTAINED,
                    abstention_reason=f"comparison_failed:{type(exc).__name__}",
                )
            entries.append(PairwiseReportEntry(arm_id=arm_id, candidate_label=label, verdict=verdict))
        return tuple(entries)

    def _select(self, search: _Search, note: str) -> W2SearchResult:
        if self._cancelled:
            return self._result(search, "cancelled", "cancelled", detail="search cancelled")
        if self._clock() >= search.objective.aggregate_limits.deadline_at:
            return self._result(search, "failed", "admission_rejected_deadline", detail="expired before selection")
        shared: list[SharedSelection] = []

        assessment_refused: list[str] = []

        def work() -> StageWorkResult:
            selection = self._cheapest_of_equals(search, self._shared_selection(search, note))
            gate = search.model_calls
            # A refused assessment call withholds the selection; a refused advisory comparison does not.
            if gate is not None and gate.refusal is not None:
                assessment_refused.append(gate.refusal)
            pairwise = self._compare_pairs(search)
            if pairwise:
                selection = replace(selection, report=with_search_run_pairwise(selection.report, pairwise))
            shared.append(selection)
            selected = shared[0].selected_arm_id
            return StageWorkResult(True, _refs(() if selected is None else (selected,)))

        self._stage(search, AdasStage.SELECTION, work)
        selection = shared[0]
        outcome, selected = selection.outcome, selection.selected_arm_id
        status, stop_reason, detail = "completed", note, ""
        try:
            require_stage_completeness(
                self._settings.stage_records.records(
                    tenant_id=self._context.tenant_id,
                    workspace_id=self._context.workspace_id,
                    search_run_id=search.search_run_id,
                ),
                self._settings.protocol,
            )
        except AdasStageIncompleteError as incomplete:
            outcome, selected = SearchSelectionOutcome.ABSTAIN, None
            stop_reason, detail = "stage_incomplete", str(incomplete)
        gate = search.model_calls
        unaccounted = None if gate is None else gate.incomplete
        if unaccounted is not None or assessment_refused:
            outcome, selected = SearchSelectionOutcome.ABSTAIN, None
            if unaccounted is not None:
                status, stop_reason, detail = "failed", "accounting_incomplete", unaccounted
            else:
                refusal = assessment_refused[0]
                stop_reason = refusal if refusal == "budget_exhausted" else "model_call_refused"
                detail = refusal

        # Before sealing: the bundles bind the digest of the report that is persisted.
        economics = None if selected is None else self._economics(search, selected)
        if economics is not None:
            selection = replace(
                selection, report=with_search_run_economics(selection.report, _economics_summary(economics))
            )

        try:
            self._seal_evidence(search, selection, outcome, selected)
        except Exception as exc:
            outcome, selected = SearchSelectionOutcome.ABSTAIN, None
            status, stop_reason, detail = "failed", "evidence_sealing_failed", type(exc).__name__
            economics = None

        report = selection.report
        if selected is None and report.economics is not None:
            report = with_search_run_economics(report, None)
        if status != "completed" or stop_reason != note:
            report = with_search_run_status(report, f"{status}:{stop_reason}")
        issue = self._persist_report(search, report)
        if issue is not None:
            detail = f"{detail}; {issue}" if detail else issue
        result = self._result(search, status, stop_reason, detail=detail, outcome=outcome, selected=selected)
        if economics is not None and selected is not None:
            self._record_economics(search, economics)
        return result

    def _seal_evidence(
        self,
        search: _Search,
        selection: SharedSelection,
        outcome: SearchSelectionOutcome,
        selected: str | None,
    ) -> None:
        """EVIDENCE_ARCHIVAL: one sealed bundle per evaluated candidate with complete evidence."""
        accounting = _accounting(search.runner)
        settings = self._settings.selection
        policy = (
            None
            if settings is None or selection.decision is None
            else _selection_record(settings, selection.decision, selection.report.report_digest)
        )

        def work() -> StageWorkResult:
            sealed: list[str] = []
            for candidate_id, item in search.evaluated.items():
                concluded = bundle_outcome(item, outcome, selected)
                bundle_id = seal_w2_bundle(
                    archive=self._archive,
                    objective=search.objective,
                    item=item,
                    outcome=concluded,
                    accounting=accounting,
                    selection_policy=policy,
                    now=self._clock(),
                )
                if bundle_id is None:
                    continue
                sealed.append(bundle_id)
                # A composite has no single configuration delta, so it is not experience.
                if not item.composite:
                    search.sealed_outcomes[candidate_id] = concluded
            return StageWorkResult(True, _refs(sealed))

        self._stage(search, AdasStage.EVIDENCE_ARCHIVAL, work)

    def _persist_report(self, search: _Search, report: SearchRunReport) -> str | None:
        search.report_attempted = True
        try:
            persist_search_run_report(
                self._settings.report_store, report, production_mode=self._settings.production_mode
            )
        except Exception as exc:
            _LOGGER.warning("ADAS W2 selection report not persisted: %s", type(exc).__name__)
            return f"report_persistence_failed:{type(exc).__name__}"
        search.report_digest = report.report_digest
        return None

    def _cheapest_of_equals(self, search: _Search, selection: SharedSelection) -> SharedSelection:
        """Equal measured quality is decided by cost (W5-04).

        Only for the canonical comparison: with W3 settings the W3 ranking decides.
        """
        winner_id = selection.selected_arm_id
        if selection.decision is not None or winner_id is None:
            return selection
        winner = search.evaluated[winner_id]
        # A two-surface candidate is left as selected, like a composite: it has no single surface to rank.
        if winner.composite or not isinstance(winner.record.configuration_delta, W2ConfigurationDelta):
            return selection
        tied = {
            candidate_id: item
            for candidate_id, item in search.evaluated.items()
            if not item.composite
            and item.selection.outcome is SearchSelectionOutcome.SELECT_CANDIDATE
            and item.selection.utility_delta == winner.selection.utility_delta
            and not disqualifying_verdicts(self._evaluator.dataset, item.arm.run, self._evaluator.thresholds)
        }
        if len(tied) < 2:
            return selection
        monetary = {key: _total(t.monetary_consumed for t in item.trials) for key, item in tied.items()}
        # Where money does not tell the arms apart, the tokens they used do.
        costs = (
            monetary
            if len(set(monetary.values())) > 1
            else {key: _total(t.tokens_consumed for t in item.trials) for key, item in tied.items()}
        )
        ranking = rank_configurations(
            tuple(
                AdasConfigurationOption(
                    candidate_id=key,
                    surface=item.record.configuration_delta.admitted_field,
                    quality=item.selection.utility_delta or 0.0,
                    cost=costs[key],
                    tie_key=item.record.candidate_configuration_digest,
                )
                for key, item in tied.items()
                if isinstance(item.record.configuration_delta, W2ConfigurationDelta)
            ),
            admitted_surfaces=frozenset(search.objective.admitted_configuration_surface),
        )
        if not ranking.ranked or ranking.ranked[0] == winner_id:
            return selection
        chosen = ranking.ranked[0]
        cheaper = costs[chosen] != costs[winner_id]
        report = with_search_run_winner(
            selection.report,
            chosen,
            reason="equal_quality_lower_cost" if cheaper else "equal_quality_and_cost_stable_order",
            loser_reason="equal_quality_higher_cost" if cheaper else "equal_quality_and_cost_not_first_in_order",
        )
        return replace(selection, selected_arm_id=chosen, report=report)

    def _economics(self, search: _Search, selected: str) -> AdasEconomicEvaluation | None:
        """Cost per verified success of the selected arm against the baseline (W5)."""
        try:
            records = (
                self._accounting.read_records(search.runner.scope)
                if isinstance(self._accounting, OwnerAggregateAccountingAdapter)
                else None
            )
            return evaluate_search_economics(
                baseline_trials=search.baseline_trials,
                selected_trials=search.evaluated[selected].trials,
                search_records=records,
            )
        except Exception as exc:
            _LOGGER.warning("ADAS W2 economic evaluation not computed: %s", type(exc).__name__)
            return None

    def _record_economics(self, search: _Search, evaluation: AdasEconomicEvaluation) -> None:
        try:
            self._settings.journal.record_economic_evaluation(search.runner.scope, search.search_run_id, evaluation)
        except Exception as exc:
            _LOGGER.warning("ADAS W2 economic evaluation not recorded: %s", type(exc).__name__)

    def _complete_experience(self, search: _Search, result: W2SearchResult) -> None:
        """After the run is recorded: follow-up for every search, publication for a completed one."""
        follow_up = (
            None
            if self._experience is None
            else self._experience.after_search(
                objective=search.objective,
                search_run_id=search.search_run_id,
                retrieval_enabled=self._settings.protocol.experience_retrieval_enabled,
            )
        )
        published: list[ExperiencePublicationResult] = []
        if result.status == "completed" and result.stop_reason != "stage_incomplete":
            for candidate_id, outcome in search.sealed_outcomes.items():
                item = publish_experience(self._publication, search.objective, candidate_id, outcome)
                if item is not None:
                    published.append(item)
        self._experience_results[search.search_run_id] = AdasSearchExperienceResult(
            search.search_run_id, follow_up, tuple(published)
        )

    def _finish(self, search: _Search, result: W2SearchResult) -> W2SearchResult:
        """Persist the report of an early terminal path, the budget report and the result."""
        if not search.report_attempted:
            try:
                report = select_search_run(
                    scope=SelectionRunScope(
                        tenant_id=self._context.tenant_id,
                        workspace_id=self._context.workspace_id,
                        search_run_id=search.search_run_id,
                        objective_id=search.objective.objective_id,
                    ),
                    dataset=self._evaluator.dataset,
                    baseline=None,
                    candidates=(),
                    unevaluated=_unevaluated(search, include_evaluated=True),
                    run_status=f"{result.status}:{result.stop_reason}",
                    search_note=result.stop_reason,
                ).report
            except Exception as exc:
                _LOGGER.warning("ADAS W2 selection report not built: %s", type(exc).__name__)
            else:
                if self._persist_report(search, report) is None:
                    result = result.model_copy(update={"report_digest": search.report_digest})
        budget = search.runner.budget_report()
        self._budget_reports[search.search_run_id] = budget
        # A search refused before its envelope was declared has nothing durable to close.
        if search.merge is not None:
            try:
                self._settings.budget_store.save_report(
                    search.runner.scope, search.search_run_id, budget, now=self._clock()
                )
            except Exception as exc:
                _LOGGER.warning("ADAS W2 budget report not persisted: %s", type(exc).__name__)
        self._store.append_search_result(result)
        self._complete_experience(search, result)
        return result

    def _result(
        self,
        search: _Search,
        status: str,
        stop_reason: str,
        *,
        detail: str = "",
        outcome: SearchSelectionOutcome = SearchSelectionOutcome.ABSTAIN,
        selected: str | None = None,
    ) -> W2SearchResult:
        runner = search.runner
        baseline = search.baseline
        return W2SearchResult(
            search_run_id=search.search_run_id,
            objective_id=search.objective.objective_id,
            tenant_id=self._context.tenant_id,
            workspace_id=self._context.workspace_id,
            status=status,
            selection_outcome=outcome,
            selected_candidate_id=selected,
            stop_reason=stop_reason,
            detail=detail,
            baseline_execution_id=None if baseline is None else baseline.tuning.execution_id or None,
            execution_ids=runner.execution_ids,
            candidates=tuple(search.verdicts.values()),
            resource_accounting=_accounting(runner),
            used_experience_ids=search.used_experience_ids,
            allocation_stop_reason=search.allocation_stop_reason,
            report_digest=search.report_digest,
        )


def _accounting(runner: W2TrialRunner) -> W2ResourceAccounting:
    return W2ResourceAccounting(
        tokens_consumed=None if runner.tokens_unknown else runner.tokens_consumed,
        monetary_consumed=None if runner.monetary_unknown else runner.monetary_consumed,
        root_executions_consumed=runner.dispatched,
    )


def _unevaluated(search: _Search, *, include_evaluated: bool = False) -> tuple[UnevaluatedCandidate, ...]:
    return tuple(
        UnevaluatedCandidate(
            arm_id=verdict.candidate_id,
            reasons=verdict.gate_rule_ids or ("not_evaluated",),
            composite=verdict.composite,
        )
        for verdict in search.verdicts.values()
        if include_evaluated or verdict.candidate_id not in search.evaluated
    )


def _refs(values: Iterable[object]) -> tuple[str, ...]:
    """Only well-formed identifiers become stage references."""
    return tuple(item for item in values if isinstance(item, str) and _REF.fullmatch(item))


def _total(values: Iterable[float | None]) -> float | None:
    """Sum of measured amounts; one unknown amount makes the total unknown."""
    found = tuple(values)
    known = tuple(value for value in found if value is not None)
    return sum(known) if found and len(known) == len(found) else None


def _economics_summary(evaluation: AdasEconomicEvaluation) -> RunEconomicsSummary:
    return RunEconomicsSummary(
        conclusion=evaluation.conclusion,
        quality_conclusion=evaluation.quality_conclusion,
        cost_conclusion=evaluation.cost_conclusion,
        paired_tasks=evaluation.paired_tasks,
    )


def _arm_output(outcome: AdasRootExecutionOutcome, digest: str) -> AdasArmOutput:
    return AdasArmOutput(
        execution_id=outcome.execution_id,
        final_response=outcome.final_response,
        configuration_digest=digest,
        tokens_consumed=outcome.tokens_consumed,
        scenario_outputs=outcome.scenario_outputs,
    )
