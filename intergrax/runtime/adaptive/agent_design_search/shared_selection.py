# © Artur Czarnecki. All rights reserved.

"""Shared selection over a baseline and N evaluated candidates, single changes and composites (AHS-W3-04).

Both ADAS controllers decide through ``select_search_run`` and keep the returned report with
``persist_search_run_report``. The rules:

* a candidate can win only if the canonical comparison selected it with a measured gain above the
  baseline; a tie keeps the baseline;
* a candidate with a failed rule or human verdict is never selected;
* with selection settings the W3 gates of ``select_among_candidates`` (mandatory limits, leakage,
  overfitting, noise, priority ranking) apply on top: they can withdraw a selection, never grant one;
* between candidates that both beat the baseline at equal gain, a single change wins over a composite;
* insufficient evidence abstains explicitly, and the order of the candidates changes nothing.

A decision is advisory input to governance-owned promotion and grants nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset, EvalThresholds
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    ArmStatus,
    SelectionDecision,
    SelectionDecisionKind,
    select_among_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    SelectionPolicy,
    require_bound_evidence,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import Rubric, RubricAssessorPort
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    ReportOutcome,
    RunReportEntry,
    SearchRunReport,
    SelectionReportStore,
    disqualifying_verdicts,
    ensure_report_store_durable,
    scenario_class_results,
    seal_search_run_report,
)
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import RobustnessPolicy

_SINGLE_PREFERRED = "single_change_preferred_at_equal_gain"


class SharedSelectionSettings(Protocol):
    """W3 gate settings; ``AdasSelectionSettings`` satisfies this shape."""

    @property
    def policy(self) -> SelectionPolicy: ...

    @property
    def blinding_salt(self) -> bytes: ...

    @property
    def assessor(self) -> RubricAssessorPort | None: ...

    @property
    def rubric(self) -> Rubric | None: ...

    @property
    def robustness(self) -> RobustnessPolicy | None: ...


@dataclass(frozen=True, slots=True)
class SelectionRunScope:
    """Tenant and workspace come from the admission context, never from a candidate."""

    tenant_id: str
    workspace_id: str
    search_run_id: str
    objective_id: str


@dataclass(frozen=True, slots=True)
class SelectionCandidate:
    """One evaluated candidate with the verdict of its canonical baseline comparison."""

    arm: ArmEvidence
    comparison_outcome: SearchSelectionOutcome
    utility_delta: float | None
    composite: bool = False


@dataclass(frozen=True, slots=True)
class UnevaluatedCandidate:
    """A proposed candidate that never reached evaluation (static gate, execution failure, limits)."""

    arm_id: str
    reasons: tuple[str, ...]
    composite: bool = False


@dataclass(frozen=True, slots=True)
class SharedSelection:
    outcome: SearchSelectionOutcome
    selected_arm_id: str | None
    # The W3 decision, when selection settings were given and a candidate was evaluated.
    decision: SelectionDecision | None
    report: SearchRunReport


def _beats_baseline(item: SelectionCandidate) -> bool:
    return (
        item.comparison_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
        and item.utility_delta is not None
        and item.utility_delta > 0
    )


def _entry(
    item: SelectionCandidate,
    dataset: EvalDataset,
    outcome: ReportOutcome,
    reasons: tuple[str, ...],
    **extra: Any,
) -> RunReportEntry:
    return RunReportEntry(
        arm_id=item.arm.arm_id,
        role="candidate",
        outcome=outcome,
        reasons=reasons,
        scenario_results=scenario_class_results(dataset, item.arm.run),
        composite=item.composite,
        comparison_outcome=item.comparison_outcome,
        utility_delta=item.utility_delta,
        **extra,
    )


def _baseline_entry(
    dataset: EvalDataset, baseline: ArmEvidence, outcome: ReportOutcome, reasons: tuple[str, ...]
) -> RunReportEntry:
    return RunReportEntry(
        arm_id=baseline.arm_id,
        role="baseline",
        outcome=outcome,
        reasons=reasons,
        scenario_results=scenario_class_results(dataset, baseline.run),
    )


@dataclass(frozen=True, slots=True)
class _Verdict:
    kind: SelectionDecisionKind
    reason: str
    digest: str
    outcome: SearchSelectionOutcome
    selected: str | None
    entries: tuple[RunReportEntry, ...]
    decision: SelectionDecision | None = None


def _no_selection_outcome(candidates: tuple[SelectionCandidate, ...]) -> SearchSelectionOutcome:
    """The baseline is retained only when every comparison said so; anything else abstains."""
    if candidates and all(c.comparison_outcome is SearchSelectionOutcome.RETAIN_BASELINE for c in candidates):
        return SearchSelectionOutcome.RETAIN_BASELINE
    return SearchSelectionOutcome.ABSTAIN


def _compare_only(
    dataset: EvalDataset,
    baseline: ArmEvidence,
    candidates: tuple[SelectionCandidate, ...],
    thresholds: EvalThresholds | None,
) -> _Verdict:
    """Without W3 settings: highest measured gain; on a tie the single change wins over the composite."""
    failures = {c.arm.arm_id: disqualifying_verdicts(dataset, c.arm.run, thresholds) for c in candidates}
    winners = [c for c in candidates if _beats_baseline(c) and not failures[c.arm.arm_id]]
    best = min(
        winners,
        key=lambda c: (-(c.utility_delta or 0.0), c.composite, c.arm.run.result_digest, c.arm.arm_id),
        default=None,
    )
    selected = None if best is None else best.arm.arm_id
    outcome = SearchSelectionOutcome.SELECT_CANDIDATE if best is not None else _no_selection_outcome(candidates)
    if best is not None:
        kind, reason = SelectionDecisionKind.SELECT_CANDIDATE, "candidate_improves_on_baseline"
    elif outcome is SearchSelectionOutcome.RETAIN_BASELINE:
        kind, reason = SelectionDecisionKind.RETAIN_BASELINE, "no_candidate_improves_on_baseline"
    else:
        kind, reason = SelectionDecisionKind.INSUFFICIENT_EVIDENCE, "comparison_evidence_insufficient"

    entries = [
        _baseline_entry(
            dataset,
            baseline,
            ReportOutcome.NOT_IMPROVED if selected else ReportOutcome.BASELINE_RETAINED,
            ("replaced_by_selected_candidate",) if selected else (reason,),
        )
    ]
    for item in sorted(candidates, key=lambda c: c.arm.arm_id):
        arm_id = item.arm.arm_id
        if arm_id == selected:
            entry = _entry(item, dataset, ReportOutcome.SELECTED, (reason,))
        elif failures[arm_id]:
            entry = _entry(item, dataset, ReportOutcome.MANDATORY_FAILURE, failures[arm_id])
        elif item.comparison_outcome is SearchSelectionOutcome.ABSTAIN:
            entry = _entry(item, dataset, ReportOutcome.INSUFFICIENT_EVIDENCE, ("comparison_abstained",))
        elif best is not None and _beats_baseline(item):
            tied = item.composite and not best.composite and item.utility_delta == best.utility_delta
            why = _SINGLE_PREFERRED if tied else "outranked_by_selected_candidate"
            entry = _entry(item, dataset, ReportOutcome.OUTRANKED, (why,))
        else:
            entry = _entry(item, dataset, ReportOutcome.NOT_IMPROVED, ("no_improvement_on_baseline",))
        entries.append(entry)
    digest = stable_payload_hash(
        {
            "basis": "canonical_comparison",
            "selected": selected,
            "baseline": baseline.run.result_digest,
            "candidates": [
                [c.arm.arm_id, c.arm.run.result_digest, c.comparison_outcome.value, c.utility_delta, c.composite]
                for c in sorted(candidates, key=lambda c: c.arm.arm_id)
            ],
        }
    )
    return _Verdict(kind, reason, digest, outcome, selected, tuple(entries))


def _gated(
    scope: SelectionRunScope,
    dataset: EvalDataset,
    baseline: ArmEvidence,
    candidates: tuple[SelectionCandidate, ...],
    settings: SharedSelectionSettings,
    thresholds: EvalThresholds | None,
) -> _Verdict:
    """The W3 gates and ranking over every candidate; only a compared winner may be selected."""
    decision = select_among_candidates(
        tenant_id=scope.tenant_id,
        dataset=dataset,
        policy=settings.policy,
        baseline=baseline,
        candidates=tuple(c.arm for c in candidates),
        blinding_salt=settings.blinding_salt,
        assessor=settings.assessor,
        rubric=settings.rubric,
        robustness=settings.robustness,
        eligible_arm_ids=frozenset(c.arm.arm_id for c in candidates if _beats_baseline(c)),
        composite_arm_ids=frozenset(c.arm.arm_id for c in candidates if c.composite),
        thresholds=thresholds,
    )
    selected = decision.selected_arm_id
    if selected is not None:
        outcome = SearchSelectionOutcome.SELECT_CANDIDATE
    elif decision.search_outcome is SearchSelectionOutcome.ABSTAIN:
        outcome = SearchSelectionOutcome.ABSTAIN
    else:
        # A selection the gates withdrew abstains: it is no proof that the baseline is better.
        outcome = _no_selection_outcome(candidates)

    base = decision.baseline
    if base.status is not ArmStatus.ACCEPTABLE:
        base_outcome = ReportOutcome.BASELINE_NOT_JUDGED
        base_reasons = (*base.scorecard.mandatory_failures, *base.scorecard.evidence_gaps)
    elif selected is None:
        base_outcome, base_reasons = ReportOutcome.BASELINE_RETAINED, (decision.reason,)
    else:
        base_outcome, base_reasons = ReportOutcome.NOT_IMPROVED, ("replaced_by_selected_candidate",)

    assessments = {item.arm_id: item for item in decision.candidates}
    entries = [_baseline_entry(dataset, baseline, base_outcome, base_reasons)]
    for item in sorted(candidates, key=lambda c: c.arm.arm_id):
        assessed = assessments[item.arm.arm_id]
        reasons: tuple[str, ...]
        if item.arm.arm_id == selected:
            verdict, reasons = ReportOutcome.SELECTED, (decision.reason,)
        elif assessed.status is ArmStatus.MANDATORY_FAILURE:
            verdict, reasons = ReportOutcome.MANDATORY_FAILURE, assessed.scorecard.mandatory_failures
        elif assessed.status is ArmStatus.ROBUSTNESS_REJECTED:
            verdict, reasons = ReportOutcome.ROBUSTNESS_REJECTED, tuple(f.reason for f in assessed.findings)
        elif assessed.status is ArmStatus.INSUFFICIENT_EVIDENCE:
            verdict = ReportOutcome.INSUFFICIENT_EVIDENCE
            reasons = (*assessed.scorecard.evidence_gaps, *(f.reason for f in assessed.findings))
        elif item.comparison_outcome is SearchSelectionOutcome.ABSTAIN:
            verdict, reasons = ReportOutcome.INSUFFICIENT_EVIDENCE, ("comparison_abstained",)
        elif item.arm.arm_id in decision.composite_yielded:
            verdict, reasons = ReportOutcome.OUTRANKED, (_SINGLE_PREFERRED,)
        elif selected is not None and _beats_baseline(item):
            verdict, reasons = ReportOutcome.OUTRANKED, ("outranked_by_selected_candidate",)
        else:
            verdict, reasons = ReportOutcome.NOT_IMPROVED, ("no_improvement_on_baseline",)
        entries.append(_entry(item, dataset, verdict, reasons, findings=assessed.findings))
    kind, reason = decision.kind, decision.reason
    abstained = any(c.comparison_outcome is SearchSelectionOutcome.ABSTAIN for c in candidates)
    if kind is SelectionDecisionKind.RETAIN_BASELINE and abstained and outcome is SearchSelectionOutcome.ABSTAIN:
        # The gates saw no improvement, but a comparison could not be made: that is no retention.
        kind, reason = SelectionDecisionKind.INSUFFICIENT_EVIDENCE, "comparison_evidence_insufficient"
    return _Verdict(kind, reason, decision.decision_digest, outcome, selected, tuple(entries), decision)


def _nothing_evaluated(scope: SelectionRunScope, dataset: EvalDataset, baseline: ArmEvidence | None) -> _Verdict:
    reason = "baseline_not_evaluated" if baseline is None else "no_candidate_evaluated"
    entries = (
        () if baseline is None else (_baseline_entry(dataset, baseline, ReportOutcome.BASELINE_NOT_JUDGED, (reason,)),)
    )
    digest = stable_payload_hash(
        {"reason": reason, "search_run_id": scope.search_run_id, "dataset": dataset.content_digest}
    )
    return _Verdict(
        SelectionDecisionKind.INSUFFICIENT_EVIDENCE, reason, digest, SearchSelectionOutcome.ABSTAIN, None, entries
    )


def select_search_run(
    *,
    scope: SelectionRunScope,
    dataset: EvalDataset,
    baseline: ArmEvidence | None,
    candidates: tuple[SelectionCandidate, ...],
    unevaluated: tuple[UnevaluatedCandidate, ...] = (),
    settings: SharedSelectionSettings | None = None,
    run_status: str = "completed",
    search_note: str = "",
    thresholds: EvalThresholds | None = None,
) -> SharedSelection:
    """Decide one search run and build its report. Nothing is persisted here."""
    arm_ids = [c.arm.arm_id for c in candidates] + [u.arm_id for u in unevaluated]
    if baseline is not None:
        arm_ids.append(baseline.arm_id)
    elif candidates:
        raise EvalContractError("candidates cannot be judged without baseline evidence")
    if len(set(arm_ids)) != len(arm_ids):
        raise EvalContractError("arm ids must be unique")
    if settings is not None and settings.rubric is not None and settings.rubric.objective_id != scope.objective_id:
        raise EvalContractError("rubric is bound to another objective")
    for arm in (() if baseline is None else (baseline,)) + tuple(c.arm for c in candidates):
        require_bound_evidence(tenant_id=scope.tenant_id, dataset=dataset, arm=arm)

    if baseline is None or not candidates:
        verdict = _nothing_evaluated(scope, dataset, baseline)
    elif settings is None:
        verdict = _compare_only(dataset, baseline, candidates, thresholds)
    else:
        verdict = _gated(scope, dataset, baseline, candidates, settings, thresholds)

    skipped = tuple(
        RunReportEntry(
            arm_id=item.arm_id,
            role="candidate",
            outcome=ReportOutcome.NOT_EVALUATED,
            reasons=item.reasons,
            scenario_results=(),
            composite=item.composite,
        )
        for item in sorted(unevaluated, key=lambda u: u.arm_id)
    )
    robustness = None if settings is None or settings.robustness is None else settings.robustness.record()
    report = seal_search_run_report(
        basis="canonical_comparison" if settings is None else "w3_selection",
        tenant_id=scope.tenant_id,
        workspace_id=scope.workspace_id,
        search_run_id=scope.search_run_id,
        objective_id=scope.objective_id,
        run_status=run_status,
        search_note=search_note,
        dataset_digest=dataset.content_digest,
        robustness=robustness,
        search_outcome=verdict.outcome,
        decision_kind=verdict.kind,
        decision_reason=verdict.reason,
        decision_digest=verdict.digest,
        selected_arm_id=verdict.selected,
        entries=verdict.entries + skipped,
    )
    return SharedSelection(verdict.outcome, verdict.selected, verdict.decision, report)


def persist_search_run_report(
    store: SelectionReportStore, report: SearchRunReport, *, production_mode: bool = True
) -> None:
    """Keep the report. Production mode refuses a volatile store (``DurableReportStoreRequired``)."""
    ensure_report_store_durable(store, production_mode=production_mode)
    store.put_run(report)
