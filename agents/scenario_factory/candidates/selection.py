# © Artur Czarnecki. All rights reserved.

"""Pure champion selection over recorded evaluations and the predeclared metrics.

A candidate is ELIGIBLE only with a PASS verdict, a passed code verdict, every planned
result PASS, accepted safety gates for the very tree that ran, and every declared metric
present and within its threshold. Ranking is lexicographic in the declared metric order.

The champion is replaced only by an eligible candidate that is strictly better. It is
also replaced when it is proven DISQUALIFIED; when its evidence is merely incomplete it is
kept, because nothing can be compared with it. Equal challengers without a champion (or
both better than it) are ordered by candidate id.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agents.scenario_factory.safety import GateStatus, SafetyReport

from .contracts import (
    BusinessMetrics,
    CandidateFinding,
    CandidateStatus,
    ChampionDecision,
    MetricRule,
    SafetyEvidence,
)
from .evidence import CandidateEvidence

SECURITY_REGRESSION = "security_regression"
POLICY_REGRESSION = "policy_regression"
SAFETY_REJECTED = "safety_gates_rejected"
_COUNTERS = ("runtime_ms_p50", "cost_total_minor")


@dataclass(frozen=True, slots=True)
class AssessedCandidate:
    finding: CandidateFinding
    metrics: BusinessMetrics

    @property
    def candidate_id(self) -> str:
        return self.finding.candidate_id

    @property
    def regressed(self) -> bool:
        return bool({SECURITY_REGRESSION, POLICY_REGRESSION, SAFETY_REJECTED} & set(self.finding.reasons))


@dataclass(frozen=True, slots=True)
class Selection:
    champion_after: str | None
    decision: ChampionDecision
    rationale: str


def recorded_metrics(candidate: CandidateEvidence) -> BusinessMetrics:
    """Pass rate from the report cases; runtime and cost from the recorded counters."""
    values: dict[str, int] = {}
    report = candidate.report
    if report is not None and report.cases:
        passed = sum(case.result == "PASS" for case in report.cases)
        values["acceptance_pass_rate_bp"] = passed * 10000 // len(report.cases)
    counters = (candidate.evaluated.cost_counters if candidate.evaluated else None) or {}
    for name in _COUNTERS:
        value = counters.get(name)
        if type(value) is int and value >= 0:
            values[name] = value
    return BusinessMetrics.model_validate(values)


def safety_evidence(report: SafetyReport) -> SafetyEvidence:
    return SafetyEvidence(
        tree_digest=report.tree_digest,
        accepted=report.accepted,
        failed_gates=tuple({result.gate.value for result in report.results if result.status is not GateStatus.PASSED}),
    )


def _within(rule: MetricRule, value: int) -> bool:
    return value >= rule.threshold if rule.direction == "HIGHER_IS_BETTER" else value <= rule.threshold


def assess(
    candidate: CandidateEvidence,
    rules: Sequence[MetricRule],
    safety: SafetyReport | None,
) -> AssessedCandidate:
    """Status of one candidate with every reason; the business result is not judged again."""
    disqualified: set[str] = set()
    missing: set[str] = set()
    metrics = recorded_metrics(candidate)
    verdict, report = candidate.verdict, candidate.report
    evidence = None if safety is None else safety_evidence(safety)
    if verdict is None or report is None:
        missing.add("verdict_missing")
    else:
        results = {verdict.overall, report.business_verdict, *(item.result for item in verdict.criteria)}
        if "BLOCKED_POLICY" in results or any(case.result == "BLOCKED_POLICY" for case in report.cases):
            disqualified.add(POLICY_REGRESSION)
        if any(case.kind == "SECURITY" and case.result in ("FAIL", "BLOCKED_POLICY") for case in report.cases):
            disqualified.add(SECURITY_REGRESSION)
        if "FAIL" in results or report.code_verdict == "FAILED":
            disqualified.add("verdict_fail")
        if results & {"INSUFFICIENT_EVIDENCE", "BLOCKED_ENVIRONMENT"}:
            missing.add("verdict_not_pass")
        if report.code_verdict in ("BLOCKED", "ERROR") or not report.all_test_results_pass:
            missing.add("run_not_passed")
    if evidence is None:
        missing.add("safety_missing")
    elif report is not None and evidence.tree_digest not in (None, report.package_tree_digest):
        missing.add("safety_of_another_tree")
    elif not evidence.accepted:
        disqualified.add(SAFETY_REJECTED)
    for rule in rules:
        value = metrics.value_of(rule.metric)
        if value is None:
            missing.add(f"metric_missing:{rule.metric}")
        elif not _within(rule, value):
            disqualified.add(f"threshold_missed:{rule.metric}")
    status: CandidateStatus = "DISQUALIFIED" if disqualified else "INSUFFICIENT_EVIDENCE" if missing else "ELIGIBLE"
    finding = CandidateFinding(
        candidate_id=candidate.candidate_id,
        status=status,
        reasons=tuple(disqualified | missing),
        verdict_digest=None if verdict is None else verdict.canonical_digest,
        evaluation_report_ref=None if report is None else report.artifact_ref(),
        safety=evidence,
    )
    return AssessedCandidate(finding=finding, metrics=metrics)


def _rank(candidate: AssessedCandidate, rules: Sequence[MetricRule]) -> tuple[int, ...]:
    """Smaller is better; only ever called for candidates that have every declared metric."""
    values = ((rule, candidate.metrics.value_of(rule.metric)) for rule in rules)
    return tuple(
        (-value if rule.direction == "HIGHER_IS_BETTER" else value) for rule, value in values if value is not None
    )


def select_champion(
    assessed: Mapping[str, AssessedCandidate],
    champion: str | None,
    rules: Sequence[MetricRule],
) -> Selection:
    eligible = sorted(
        (item for item in assessed.values() if item.finding.status == "ELIGIBLE"),
        key=lambda item: (_rank(item, rules), item.candidate_id),
    )
    best = eligible[0] if eligible else None
    if champion is None:
        if best is None:
            return Selection(None, "NO_CHAMPION", "No candidate is eligible.")
        return Selection(
            best.candidate_id,
            "FIRST_CHAMPION",
            f"No champion existed; {best.candidate_id} is the best eligible candidate on the declared metrics.",
        )
    holder = assessed.get(champion)
    if holder is None or holder.finding.status == "INSUFFICIENT_EVIDENCE":
        return Selection(champion, "CHAMPION_KEPT", f"Evidence of champion {champion} is incomplete; it is kept.")
    if best is None:
        return Selection(champion, "CHAMPION_KEPT", f"No candidate is eligible; champion {champion} is kept.")
    if holder.finding.status == "DISQUALIFIED":
        reasons = ", ".join(holder.finding.reasons)
        return Selection(
            best.candidate_id,
            "CHAMPION_REPLACED",
            f"Champion {champion} is disqualified ({reasons}); {best.candidate_id} is eligible.",
        )
    if best.candidate_id != champion and _rank(best, rules) < _rank(holder, rules):
        decisive = next(
            rule for rule in rules if best.metrics.value_of(rule.metric) != holder.metrics.value_of(rule.metric)
        ).metric
        return Selection(
            best.candidate_id,
            "CHAMPION_REPLACED",
            f"{best.candidate_id} is better than {champion} on {decisive}: "
            f"{best.metrics.value_of(decisive)} against {holder.metrics.value_of(decisive)}.",
        )
    return Selection(champion, "CHAMPION_KEPT", f"No eligible candidate is better than champion {champion}.")
