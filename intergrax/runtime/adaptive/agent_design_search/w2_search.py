# © Artur Czarnecki. All rights reserved.

"""W2 propose-probe-compose search: bounded, configuration-only, LAB.

One iteration: baseline, at most two single-change candidates, at most one composite. It adds no
execution engine, budget authority or promotion authority, and fails closed.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

from intergrax.contracts.execution_budget_ledger_port import ExecutionBudgetLedgerPort
from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AgentDesignArchive,
    freeze_candidate_record,
)
from intergrax.runtime.adaptive.agent_design_search.candidate_evaluator import (
    AdasArmOutput,
    AgentCandidateEvaluator,
    ComparativeSelection,
)
from intergrax.runtime.adaptive.agent_design_search.canonical_execution_adapter import (
    AdasProductionExecution,
    resolve_experiment_bridge,
)
from intergrax.runtime.adaptive.agent_design_search.composition import (
    CompositionRejected,
    W2EvaluatedParent,
    compose_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateRecord,
    AgentCandidateStatus,
    SearchSelectionOutcome,
    W2AgentCandidateDraft,
    W2AgentDesignObjective,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasExperimentBridge,
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
    AdasScenarioDispatch,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.hooks import AgentDesignContext
from intergrax.runtime.adaptive.agent_design_search.search_controller import (
    AdasAdmissionContext,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import (
    AdasArmCostBound,
    AdasSearchBudgetReport,
    AdasSearchEnvelope,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import (
    AgentStaticGate,
    StaticGateDecision,
    w2_executed_digest,
)
from intergrax.runtime.adaptive.agent_design_search.strategies import W2_MAX_CANDIDATES_CAP
from intergrax.runtime.adaptive.agent_design_search.trials import (
    AdasReservingAccountingPort,
    AdasTrialStopped,
    W2TrialRunner,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import (
    InMemoryW2Store,
    W2CandidateVerdict,
    W2ResourceAccounting,
    W2SearchResult,
)

_MAX_SINGLES = W2_MAX_CANDIDATES_CAP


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


@dataclass(slots=True)
class _Search:
    objective: W2AgentDesignObjective
    search_run_id: str
    runner: W2TrialRunner
    scenarios: tuple[AdasScenarioDispatch, ...] = ()
    verdicts: dict[str, W2CandidateVerdict] = field(default_factory=dict)
    baseline: AdasRootExecutionOutcome | None = None


class W2DesignSearchController:
    def __init__(
        self,
        *,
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
    ) -> None:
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

    def request_cancel(self) -> None:
        self._cancelled = True

    def budget_report(self, search_run_id: str) -> AdasSearchBudgetReport | None:
        """The envelope-versus-consumption report of a finished search, taken when it ended."""
        return self._budget_reports.get(search_run_id)

    async def run(self, objective: W2AgentDesignObjective) -> W2SearchResult:
        """Return and persist the terminal result; every failure abstains."""
        limits = objective.aggregate_limits
        # Declared once from the authorized objective; the accounting authority enforces it.
        envelope = AdasSearchEnvelope.from_w2_limits(limits)
        search = _Search(
            objective=objective,
            search_run_id=f"run_{uuid.uuid4().hex[:24]}",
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
            ),
        )
        # A search of a foreign scope is refused before anything is read or written.
        scope = (self._context.tenant_id, self._context.workspace_id)
        if (objective.tenant_id, objective.workspace_id) != scope:
            result = self._result(search, "failed", "baseline_binding_rejected", detail="scope_mismatch")
            self._budget_reports[search.search_run_id] = search.runner.budget_report()
            return result
        try:
            result = await self._search(search)
        except asyncio.CancelledError:
            self._store.append_search_result(self._result(search, "cancelled", "cancelled", detail="task cancelled"))
            self._budget_reports[search.search_run_id] = search.runner.budget_report()
            raise
        except AdasTrialStopped as stop:
            # A stop the runner did not record itself (an arm request that could not be built).
            search.runner.note_stop(stop, ())
            status = "cancelled" if stop.reason == "cancelled" else "failed"
            result = self._result(search, status, stop.reason, detail=stop.detail)
        except Exception as exc:
            result = self._result(search, "failed", "search_stage_failed", detail=type(exc).__name__)
        self._store.append_search_result(result)
        self._budget_reports[search.search_run_id] = search.runner.budget_report()
        return result

    async def _search(self, search: _Search) -> W2SearchResult:
        objective = search.objective
        decision, values = self._gate.resolve_w2_baseline(
            objective=objective,
            authoritative_tenant_id=self._context.tenant_id,
            authoritative_workspace_id=self._context.workspace_id,
        )
        if values is None:
            return self._result(search, "failed", "baseline_binding_rejected", detail=",".join(decision.rule_ids))
        if not self._evaluator.matches_objective(objective):
            return self._result(search, "failed", "evaluation_dataset_rejected", detail="eval_dataset_mismatch")
        scenarios = self._evaluator.scenario_dispatches(self._task_input)
        if scenarios is None or (scenarios and not self._bridge.dispatches_scenarios):
            return self._result(
                search,
                "failed",
                "evaluation_dataset_rejected",
                detail="eval_scenario_input_unbound",
            )
        search.scenarios = scenarios
        merge, width = values
        search.runner.open()

        (baseline,) = await search.runner.run((self._request(search, "baseline", merge, width),))
        search.baseline = baseline
        if not baseline.succeeded:
            return self._result(
                search,
                "failed",
                "baseline_execution_failed",
                detail=baseline.failure_reason or "unknown",
            )

        drafts = self._strategy.propose(
            objective=objective,
            search_run_id=search.search_run_id,
            baseline_merge_strategy=merge,
            baseline_max_parallel_nodes=width,
            context=AgentDesignContext(
                tenant_id=self._context.tenant_id,
                workspace_id=self._context.workspace_id,
                objective_id=objective.objective_id,
                search_run_id=search.search_run_id,
                task_class=objective.task_class,
                correlation_id=objective.envelope.correlation_id,
                trace_id=objective.envelope.trace_id,
            ),
        )
        cap = min(_MAX_SINGLES, objective.aggregate_limits.max_candidates)
        if len(drafts) > cap or len({item.candidate_id for item in drafts}) != len(drafts):
            return self._result(search, "failed", "proposal_rejected", detail="over_cap_or_duplicate_identity")
        if not drafts:
            return self._result(search, "completed", "no_candidate")

        passed = self._gate_drafts(search, drafts, merge, width)
        if not passed:
            reason = "repeated_gate_failure" if len(drafts) > 1 else "static_gate_rejected"
            return self._result(search, "completed", reason)

        # Candidates beyond the execution limit are not dispatched and stay unevaluated.
        room = objective.aggregate_limits.max_root_executions - search.runner.dispatched
        runnable = passed[:room]
        requests: list[AdasRootExecutionRequest] = []
        for draft, _ in runnable:
            delta = draft.configuration_delta
            arm_merge, arm_width = merge, width
            if delta.admitted_field == "merge_strategy":
                arm_merge = MergeStrategy(str(delta.replacement_value))
            else:
                arm_width = int(str(delta.replacement_value))
            requests.append(self._request(search, draft.candidate_id, arm_merge, arm_width))
        outcomes = await search.runner.run(requests)

        parents: list[W2EvaluatedParent] = []
        failures: list[str] = []
        for (draft, gate), outcome in zip(runnable, outcomes, strict=True):
            if not outcome.succeeded:
                failures.append(f"{draft.candidate_id}: {outcome.failure_reason or 'unknown'}")
                continue
            selection = self._evaluate(search, draft.candidate_id, draft.candidate_configuration_digest, outcome)
            self._snapshot(draft, objective, 2, AgentCandidateStatus.EVALUATED, gate, selection)
            parents.append(W2EvaluatedParent(draft, selection.candidate_result, selection.utility_delta))

        if failures:
            return self._result(search, "failed", "candidate_execution_failed", detail="; ".join(failures))
        if len(runnable) < len(passed):
            return self._select(search, "composite_skipped:search_limits")
        if self._cancelled:
            # Nothing is composed, stored or archived after cancel.
            return self._result(search, "cancelled", "cancelled", detail="search cancelled")
        note = await self._compose_and_verify(search, parents)
        return self._select(search, note)

    def _gate_drafts(
        self,
        search: _Search,
        drafts: tuple[W2AgentCandidateDraft, ...],
        baseline_merge: MergeStrategy,
        baseline_width: int | None,
    ) -> list[tuple[W2AgentCandidateDraft, StaticGateDecision]]:
        """Archive every proposal; a foreign-scope draft is rejected and never written."""
        tenant_id, workspace_id = self._context.tenant_id, self._context.workspace_id
        seen = {search.objective.baseline.baseline_configuration_digest}
        passed: list[tuple[W2AgentCandidateDraft, StaticGateDecision]] = []
        for draft in drafts:
            in_scope = (draft.tenant_id, draft.workspace_id) == (tenant_id, workspace_id)
            gate = self._gate.validate_w2_candidate(
                draft,
                objective=search.objective,
                search_run_id=search.search_run_id,
                authoritative_tenant_id=tenant_id,
                authoritative_workspace_id=workspace_id,
            )
            # Dedup on the executed values: a declared surface must not make an identical run distinct.
            executed = (
                w2_executed_digest(draft.configuration_delta, baseline_merge, baseline_width)
                or draft.candidate_configuration_digest
            )
            if gate.passed and executed in seen:
                gate = StaticGateDecision(False, "duplicate configuration", ("duplicate_configuration",), None)
            seen.add(executed)
            if in_scope:
                self._snapshot(draft, search.objective, 0, AgentCandidateStatus.DRAFT)
                status = (
                    AgentCandidateStatus.STATIC_GATE_PASSED if gate.passed else AgentCandidateStatus.STATIC_GATE_FAILED
                )
                self._snapshot(draft, search.objective, 1, status, gate)
            search.verdicts[draft.candidate_id] = W2CandidateVerdict(
                candidate_id=draft.candidate_id,
                configuration_digest=draft.candidate_configuration_digest,
                gate_rule_ids=gate.rule_ids,
            )
            if gate.passed:
                passed.append((draft, gate))
        return passed

    def _snapshot(
        self,
        draft: W2AgentCandidateDraft,
        objective: W2AgentDesignObjective,
        sequence: int,
        status: AgentCandidateStatus,
        gate: StaticGateDecision | None = None,
        selection: ComparativeSelection | None = None,
    ) -> None:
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
            agent_contract_snapshot=(
                {}
                if draft.declared_surface is None
                else {"declared_surface": draft.declared_surface.model_dump(mode="json")}
            ),
            static_gate_result=None if gate is None else gate.as_record_payload(),
            evaluation_result=(None if selection is None else selection.candidate_result.model_dump(mode="json")),
            rejection_reason=None if gate is None or gate.passed else gate.reason,
        )
        self._archive.append_candidate_snapshot(
            freeze_candidate_record(record),
            tenant_id=draft.tenant_id,
            workspace_id=draft.workspace_id,
        )

    def _request(
        self, search: _Search, label: str, merge: MergeStrategy, width: int | None
    ) -> AdasRootExecutionRequest:
        # Resolved now from the baseline profile each arm runs with, never supplied by a caller.
        settings = self._gate.w2_baseline_model_settings_digest(search.objective)
        if settings is None:
            raise AdasTrialStopped("comparability_mismatch", "model_settings")
        return AdasRootExecutionRequest(
            tenant_id=self._context.tenant_id,
            workspace_id=self._context.workspace_id,
            task_input=self._task_input,
            merge_strategy=merge,
            max_parallel_nodes=width,
            search_run_id=search.search_run_id,
            objective_id=search.objective.objective_id,
            label=label,
            # Replaced by the runner with the common per-arm envelope.
            admitted_run_budget=RunBudget(),
            scenario_inputs=search.scenarios,
            model_settings_digest=settings,
        )

    def _evaluate(
        self, search: _Search, candidate_id: str, digest: str, outcome: AdasRootExecutionOutcome
    ) -> ComparativeSelection:
        baseline = search.baseline
        if baseline is None:
            raise RuntimeError("no baseline arm")
        evaluation = self._evaluator.evaluate(
            tenant_id=self._context.tenant_id,
            candidate_id=candidate_id,
            baseline=_arm_output(baseline, search.objective.baseline.baseline_configuration_digest),
            candidate=_arm_output(outcome, digest),
        )
        selection = self._evaluator.select(objective=search.objective, evaluation=evaluation)
        search.verdicts[candidate_id] = search.verdicts[candidate_id].model_copy(
            update={
                "execution_id": outcome.execution_id,
                "evaluation": selection.candidate_result,
                "outcome": selection.outcome,
                "utility_delta": selection.utility_delta,
            }
        )
        return selection

    async def _compose_and_verify(self, search: _Search, parents: list[W2EvaluatedParent]) -> str:
        """Return the structured stop note; the composite is evaluated like any new candidate."""
        limits = search.objective.aggregate_limits
        if len(parents) < 2:
            return "composite_skipped:too_few_parents"
        if not any(item.utility_delta is not None and item.utility_delta > 0 for item in parents):
            return "composite_skipped:no_improvement"
        if limits.max_candidates <= len(search.verdicts) or limits.max_root_executions <= search.runner.dispatched:
            return "composite_skipped:search_limits"
        try:
            composite = compose_candidates(
                parents,
                objective=search.objective,
                search_run_id=search.search_run_id,
                static_gate=self._gate,
                authoritative_tenant_id=self._context.tenant_id,
                authoritative_workspace_id=self._context.workspace_id,
            )
        except CompositionRejected as rejected:
            return f"composite_rejected:{rejected.rule_id}"
        self._store.append_composite(
            composite,
            archive=self._archive,
            tenant_id=self._context.tenant_id,
            workspace_id=self._context.workspace_id,
        )
        search.verdicts[composite.composite_id] = W2CandidateVerdict(
            candidate_id=composite.composite_id,
            configuration_digest=composite.candidate_configuration_digest,
            composite=True,
        )
        request = self._request(search, composite.composite_id, composite.merge_strategy, composite.max_parallel_nodes)
        (outcome,) = await search.runner.run((request,))
        if not outcome.succeeded:
            raise AdasTrialStopped("candidate_execution_failed", outcome.failure_reason or "unknown")
        selection = self._evaluate(search, composite.composite_id, composite.candidate_configuration_digest, outcome)
        if selection.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE:
            return "composite_rejected:evaluation"
        return "composite_verified"

    def _select(self, search: _Search, note: str) -> W2SearchResult:
        if self._cancelled:
            return self._result(search, "cancelled", "cancelled", detail="search cancelled")
        if self._clock() >= search.objective.aggregate_limits.deadline_at:
            return self._result(search, "failed", "admission_rejected_deadline", detail="expired before selection")
        evaluated = [item for item in search.verdicts.values() if item.evaluation is not None]
        if not evaluated:
            # No candidate was measured: nothing supports keeping the baseline either.
            return self._result(search, "completed", note)
        # A selected candidate always carries a measured gain; a missing one is never read as zero.
        winners = [
            item
            for item in evaluated
            if item.outcome is SearchSelectionOutcome.SELECT_CANDIDATE and item.utility_delta is not None
        ]
        if winners:
            # Highest gain; on a tie the single change wins over the composite.
            best = min(
                winners,
                key=lambda item: (
                    -(item.utility_delta if item.utility_delta is not None else 0.0),
                    item.composite,
                    item.configuration_digest,
                ),
            )
            return self._result(
                search,
                "completed",
                note,
                outcome=SearchSelectionOutcome.SELECT_CANDIDATE,
                selected=best.candidate_id,
            )
        retained = all(item.outcome is SearchSelectionOutcome.RETAIN_BASELINE for item in evaluated)
        outcome = SearchSelectionOutcome.RETAIN_BASELINE if retained else SearchSelectionOutcome.ABSTAIN
        return self._result(search, "completed", note, outcome=outcome)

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
            baseline_execution_id=None if baseline is None else baseline.execution_id or None,
            execution_ids=runner.execution_ids,
            candidates=tuple(search.verdicts.values()),
            resource_accounting=W2ResourceAccounting(
                tokens_consumed=None if runner.tokens_unknown else runner.tokens_consumed,
                monetary_consumed=None if runner.monetary_unknown else runner.monetary_consumed,
                root_executions_consumed=runner.dispatched,
            ),
        )


def _arm_output(outcome: AdasRootExecutionOutcome, digest: str) -> AdasArmOutput:
    return AdasArmOutput(
        execution_id=outcome.execution_id,
        final_response=outcome.final_response,
        configuration_digest=digest,
        tokens_consumed=outcome.tokens_consumed,
        scenario_outputs=outcome.scenario_outputs,
    )
