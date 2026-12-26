# © Artur Czarnecki. All rights reserved.

"""Robust selection over a baseline and any number of candidates (AHE-W3-04).

Gates run first and are final: an arm with a mandatory failure or an evidence gap is never
ranked, assessed or selected. The result does not depend on the order candidates are given
in. A decision is advisory input to governance-owned promotion and grants nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset
from intergrax.eval.eval_comparison import compare_eval_runs
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import blind_submission, blinded_label
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    SearchSelectionOutcome,
    adas_eval_comparison_id,
)
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    LOWER_IS_BETTER,
    ArmEvidence,
    ArmScorecard,
    SelectionPolicy,
    score_arm,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    Rubric,
    RubricAssessorPort,
    RubricReport,
    RubricReportStatus,
    assess_with_rubric,
    ensure_comparable,
)
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import (
    FindingVerdict,
    RobustnessFinding,
    RobustnessPolicy,
    improvement_findings,
    leakage_findings,
    require_disjoint_partitions,
)


class SelectionDecisionKind(StrEnum):
    SELECT_CANDIDATE = "select_candidate"
    RETAIN_BASELINE = "retain_baseline"
    NO_ACCEPTABLE_CANDIDATE = "no_acceptable_candidate"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class ArmStatus(StrEnum):
    ACCEPTABLE = "acceptable"
    MANDATORY_FAILURE = "mandatory_failure"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ROBUSTNESS_REJECTED = "robustness_rejected"


class ArmAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    arm_id: str
    label: str
    status: ArmStatus
    scorecard: ArmScorecard
    eval_run_id: str
    result_digest: str
    eval_comparison_id: str | None = None
    findings: tuple[RobustnessFinding, ...] = Field(default=())


class SelectionDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    authorizes_promotion: Literal[False] = False
    tenant_id: str
    dataset_digest: str
    kind: SelectionDecisionKind
    reason: str
    selected_arm_id: str | None = None
    tie_broken: bool = False
    baseline: ArmAssessment
    candidates: tuple[ArmAssessment, ...]
    rubric_report: RubricReport | None = None
    # Composites that beat the baseline at the winner's gain and yielded to a single change.
    composite_yielded: tuple[str, ...] = ()

    @property
    def search_outcome(self) -> SearchSelectionOutcome:
        """Projection onto the W1 outcome vocabulary; both abstentions stay abstentions."""
        if self.kind is SelectionDecisionKind.SELECT_CANDIDATE:
            return SearchSelectionOutcome.SELECT_CANDIDATE
        if self.kind is SelectionDecisionKind.RETAIN_BASELINE:
            return SearchSelectionOutcome.RETAIN_BASELINE
        return SearchSelectionOutcome.ABSTAIN

    @property
    def decision_digest(self) -> str:
        payload = self.model_dump(mode="json")
        # Fields added by AHS-W3-04 are left out while empty, so earlier digests stay reproducible.
        for arm in (payload["baseline"], *payload["candidates"]):
            if not arm["findings"]:
                del arm["findings"]
        if not payload["composite_yielded"]:
            del payload["composite_yielded"]
        return stable_payload_hash(payload)


def _status(card: ArmScorecard) -> ArmStatus:
    if card.mandatory_failures:
        return ArmStatus.MANDATORY_FAILURE
    if card.evidence_gaps:
        return ArmStatus.INSUFFICIENT_EVIDENCE
    return ArmStatus.ACCEPTABLE


def _gain(card: ArmScorecard, other: ArmScorecard, policy: SelectionPolicy) -> int:
    """+1 / -1 at the first prioritised criterion that differs beyond tolerance, else 0."""
    for step in policy.priority:
        mine, theirs = card.value(step.criterion), other.value(step.criterion)
        if mine is None or theirs is None:
            raise EvalContractError("ranked criterion is unmeasured on an acceptable arm")
        delta = theirs - mine if step.criterion in LOWER_IS_BETTER else mine - theirs
        if abs(delta) > step.tolerance:
            return 1 if delta > 0 else -1
    return 0


def _keep_best(
    arms: list[ArmAssessment],
    value: Callable[[ArmAssessment], float],
    tolerance: float,
) -> list[ArmAssessment]:
    # Set-based filtering against the best value, so tolerance cannot create order bias.
    best = max(value(arm) for arm in arms)
    return [arm for arm in arms if best - value(arm) <= tolerance]


def _prioritised(arms: list[ArmAssessment], policy: SelectionPolicy) -> list[ArmAssessment]:
    for step in policy.priority:
        sign = -1.0 if step.criterion in LOWER_IS_BETTER else 1.0

        def signed(arm: ArmAssessment) -> float:
            value = arm.scorecard.value(step.criterion)
            if value is None:
                raise EvalContractError("ranked criterion is unmeasured on an acceptable arm")
            return sign * value

        arms = _keep_best(arms, signed, step.tolerance)
    return arms


def select_among_candidates(
    *,
    tenant_id: str,
    dataset: EvalDataset,
    policy: SelectionPolicy,
    baseline: ArmEvidence,
    candidates: tuple[ArmEvidence, ...],
    blinding_salt: bytes,
    assessor: RubricAssessorPort | None = None,
    rubric: Rubric | None = None,
    prior_reports: tuple[RubricReport, ...] = (),
    errors_observed: bool = False,
    robustness: RobustnessPolicy | None = None,
    eligible_arm_ids: frozenset[str] | None = None,
    composite_arm_ids: frozenset[str] = frozenset(),
) -> SelectionDecision:
    """Gate every arm, rank the acceptable ones and decide, with explicit abstention.

    ``eligible_arm_ids`` names the candidates an independent comparison also selected; it can only
    withdraw a candidate from winning, never add one. ``composite_arm_ids`` marks composites: between
    candidates that beat the baseline at equal gain a single change wins over a composite.
    """
    if (assessor is None) != (rubric is None):
        raise EvalContractError("rubric assessment needs both an assessor and a rubric")
    # Earlier assessments join this selection only under the very same rubric version.
    ensure_comparable(
        tuple(item.identity for item in prior_reports)
        + (() if rubric is None else ((rubric.objective_id, rubric.rubric_id, rubric.revision, rubric.digest),))
    )
    arms = (baseline, *candidates)
    if len({arm.arm_id for arm in arms}) != len(arms):
        raise EvalContractError("arm ids must be unique")

    def assessed(arm: ArmEvidence) -> ArmAssessment:
        card = score_arm(tenant_id=tenant_id, dataset=dataset, arm=arm, policy=policy, errors_observed=errors_observed)
        comparison_id = None
        if arm is not baseline:
            comparison_id = adas_eval_comparison_id(compare_eval_runs(baseline.run, arm.run))
        return ArmAssessment(
            arm_id=arm.arm_id,
            label=blinded_label(salt=blinding_salt, tenant_id=tenant_id, arm_id=arm.arm_id),
            status=_status(card),
            scorecard=card,
            eval_run_id=arm.run.run_id,
            result_digest=arm.run.result_digest,
            eval_comparison_id=comparison_id,
        )

    base = assessed(baseline)
    ranked = tuple(sorted((assessed(arm) for arm in candidates), key=lambda item: item.label))
    by_id = {arm.arm_id: arm for arm in candidates}
    if robustness is not None:
        require_disjoint_partitions(robustness, dataset)

        def leaks(item: ArmAssessment) -> ArmAssessment:
            # Only a positive hit rejects here; an unchecked leakage is judged for the candidates that
            # would be selected, so a candidate that cannot win does not force an abstention.
            hits = tuple(
                f for f in leakage_findings(robustness, by_id[item.arm_id]) if f.verdict is FindingVerdict.REJECTED
            )
            if not hits:
                return item
            return item.model_copy(update={"status": ArmStatus.ROBUSTNESS_REJECTED, "findings": hits})

        ranked = tuple(leaks(item) if item.status is ArmStatus.ACCEPTABLE else item for item in ranked)
    acceptable = [item for item in ranked if item.status is ArmStatus.ACCEPTABLE]

    report: RubricReport | None = None
    if assessor is not None and rubric is not None and acceptable:
        # Only arms that already passed the independent rule evidence are shown to the assessor.
        eligible = {item.arm_id for item in (base, *acceptable) if item.status is ArmStatus.ACCEPTABLE}
        submissions = tuple(
            submission
            for arm in arms
            if arm.arm_id in eligible
            and (submission := blind_submission(salt=blinding_salt, tenant_id=tenant_id, dataset=dataset, arm=arm))
            is not None
        )
        report = assess_with_rubric(port=assessor, rubric=rubric, submissions=submissions)
        if assessor.assessor in {ref for arm in arms for ref in (arm.run.agent, arm.run.model)}:
            report = report.model_copy(update={"status": RubricReportStatus.NOT_INDEPENDENT})

    def decide(
        kind: SelectionDecisionKind,
        reason: str,
        *,
        selected: str | None = None,
        tie_broken: bool = False,
        composite_yielded: tuple[str, ...] = (),
    ) -> SelectionDecision:
        return SelectionDecision(
            tenant_id=tenant_id,
            dataset_digest=dataset.content_digest,
            kind=kind,
            reason=reason,
            selected_arm_id=selected,
            tie_broken=tie_broken,
            composite_yielded=composite_yielded,
            baseline=base,
            candidates=ranked,
            rubric_report=report,
        )

    # A baseline that cannot be judged gives nothing to compare against.
    if base.status is ArmStatus.INSUFFICIENT_EVIDENCE:
        return decide(SelectionDecisionKind.INSUFFICIENT_EVIDENCE, "baseline_evidence_insufficient")

    def _improvement_review(item: ArmAssessment) -> ArmAssessment:
        assert robustness is not None
        arm = by_id[item.arm_id]
        findings = tuple(f for f in leakage_findings(robustness, arm) if f.verdict is FindingVerdict.INSUFFICIENT)
        findings += improvement_findings(
            policy=robustness,
            tenant_id=tenant_id,
            dataset=dataset,
            selection=policy,
            baseline=baseline,
            arm=arm,
            errors_observed=errors_observed,
        )
        if any(f.verdict is FindingVerdict.REJECTED for f in findings):
            status = ArmStatus.ROBUSTNESS_REJECTED
        elif findings:
            status = ArmStatus.INSUFFICIENT_EVIDENCE
        else:
            return item
        return item.model_copy(update={"status": status, "findings": findings})

    def advisory_gain(arm: ArmAssessment) -> bool:
        if report is None or not policy.advisory_may_decide:
            return False
        mine, theirs = report.score(arm.label), report.score(base.label)
        return mine is not None and theirs is not None and mine - theirs > policy.advisory_tolerance

    def compared(item: ArmAssessment) -> bool:
        return eligible_arm_ids is None or item.arm_id in eligible_arm_ids

    if base.status is ArmStatus.ACCEPTABLE:
        improved = []
        for item in acceptable:
            gain = _gain(item.scorecard, base.scorecard, policy)
            if gain > 0 or (gain == 0 and advisory_gain(item)):
                improved.append(item)
        if robustness is not None and improved:
            # Every candidate that would be selected over the baseline, the advisory path included,
            # must also survive the leakage-coverage, overfitting and noise checks.
            checked = {item.arm_id: _improvement_review(item) for item in improved}
            ranked = tuple(checked.get(item.arm_id, item) for item in ranked)
            improved = [item for item in improved if checked[item.arm_id].status is ArmStatus.ACCEPTABLE]
        improved = [item for item in improved if compared(item)]
        if not improved:
            if any(item.status is ArmStatus.INSUFFICIENT_EVIDENCE and item.findings for item in ranked):
                return decide(SelectionDecisionKind.INSUFFICIENT_EVIDENCE, "robustness_evidence_insufficient")
            if any(item.status is ArmStatus.ROBUSTNESS_REJECTED for item in ranked):
                return decide(SelectionDecisionKind.RETAIN_BASELINE, "improvement_rejected_by_robustness")
            return decide(SelectionDecisionKind.RETAIN_BASELINE, "no_candidate_improves_on_baseline")
    else:
        improved = acceptable
        if robustness is not None and improved:
            # No baseline to compare against: only the leakage coverage can still be judged.
            unchecked = {
                item.arm_id: item.model_copy(update={"status": ArmStatus.INSUFFICIENT_EVIDENCE, "findings": found})
                for item in improved
                if (
                    found := tuple(
                        f
                        for f in leakage_findings(robustness, by_id[item.arm_id])
                        if f.verdict is FindingVerdict.INSUFFICIENT
                    )
                )
            }
            ranked = tuple(unchecked.get(item.arm_id, item) for item in ranked)
            improved = [item for item in improved if item.arm_id not in unchecked]
        withheld = any(not compared(item) for item in improved)
        improved = [item for item in improved if compared(item)]
        if not improved:
            if withheld:
                return decide(SelectionDecisionKind.NO_ACCEPTABLE_CANDIDATE, "no_candidate_passed_comparison")
            if any(item.status is ArmStatus.INSUFFICIENT_EVIDENCE for item in ranked):
                return decide(SelectionDecisionKind.INSUFFICIENT_EVIDENCE, "candidate_evidence_insufficient")
            if any(item.status is ArmStatus.ROBUSTNESS_REJECTED for item in ranked):
                return decide(SelectionDecisionKind.NO_ACCEPTABLE_CANDIDATE, "candidates_rejected_by_robustness")
            return decide(SelectionDecisionKind.NO_ACCEPTABLE_CANDIDATE, "every_arm_fails_a_mandatory_gate")

    winners = _prioritised(improved, policy)
    if len(winners) > 1 and report is not None:
        scores = {item.label: report.score(item.label) for item in winners}
        if all(score is not None for score in scores.values()):
            winners = _keep_best(winners, lambda item: scores[item.label] or 0.0, policy.advisory_tolerance)
    yielded: tuple[str, ...] = ()
    singles = [item for item in winners if item.arm_id not in composite_arm_ids]
    if singles and len(singles) < len(winners):
        yielded = tuple(sorted(item.arm_id for item in winners if item.arm_id in composite_arm_ids))
        winners = singles
    # Remaining ties are equivalent under the policy; the keyed label picks without order or origin.
    winner = min(winners, key=lambda item: item.label)
    return decide(
        SelectionDecisionKind.SELECT_CANDIDATE,
        "candidate_improves_on_baseline",
        selected=winner.arm_id,
        tie_broken=len(winners) > 1,
        composite_yielded=yielded,
    )
