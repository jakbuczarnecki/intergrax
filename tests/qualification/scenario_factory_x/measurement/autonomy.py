# © Artur Czarnecki. All rights reserved.

"""AUTO-01..AUTO-12 (design section 6). The design gives one line per metric; the readings used
here are stated in each function and must be confirmed with OD-SFX-07."""

from __future__ import annotations

from agents.scenario_factory import contracts as c
from agents.scenario_factory.candidates.contracts import CandidateComparisonReport
from agents.scenario_factory.evaluation.contracts import ScenarioEvaluationReport, ScenarioEvaluationVerdict
from agents.scenario_factory.mission.operations import MissionStatusView
from agents.scenario_factory.persistence.contracts import CandidateIteration, MissionRecord

from . import timeline
from .generalization import reuse_counts
from .records import ScenarioRecords
from .values import Metric, RunContext, composite, measured, missing

_BP = "basis_points"
_REGRESSIONS = frozenset({"security_regression", "policy_regression", "safety_rejected"})


def _from_statement(records: ScenarioRecords, metric_id: str, end_at: str | None, source: str) -> Metric:
    statement = timeline.first_version(records, c.BusinessProblemStatement)
    if statement is None or end_at is None:
        return missing(metric_id, "seconds", f"no problem statement or no {source}")
    return measured(metric_id, "seconds", timeline.seconds_between(statement.created_at, end_at))


def _auto01(records: ScenarioRecords) -> Metric:
    specification = timeline.first_passing_specification(records)
    end = specification.created_at if specification else None
    return _from_statement(records, "AUTO-01", end, "specification recorded as passing validation")


def _auto02(records: ScenarioRecords, context: RunContext) -> Metric:
    """First APPROVED transition to the first BUILT transition of an agentic run."""
    if context.engineering_mode != "AGENTIC_ENGINEERING":
        return missing("AUTO-02", "seconds", "a scaffold is not a business-logic candidate")
    approved = timeline.first_transition_to(records, "APPROVED")
    built = timeline.first_transition_to(records, "BUILT")
    agentic = any(
        v[-1].job_state == "SUCCEEDED" and v[-1].mode == "AGENTIC_ENGINEERING" for v in timeline.jobs(records)
    )
    if approved is None or built is None or not agentic:
        return missing("AUTO-02", "seconds", "no approval, no BUILT transition or no succeeded agentic job")
    return measured("AUTO-02", "seconds", timeline.seconds_between(approved.created_at, built.created_at))


def _auto03(records: ScenarioRecords) -> Metric:
    """Statement to SANDBOX_CERTIFIED (independent verifier), with human wait taken out."""
    certified = timeline.first_transition_to(records, "SANDBOX_CERTIFIED")
    statement = timeline.first_version(records, c.BusinessProblemStatement)
    independent = any(
        r.qualification_level == "SANDBOX_CERTIFIED" and r.verdict == "PASS"
        for r in records.of(c.ScenarioQualificationRecord)
    )
    if certified is None or statement is None or not independent:
        return missing("AUTO-03", "seconds", "no independently accepted sandbox result is recorded")
    steps = timeline.transitions(records) or []
    wait = 0.0
    for previous, current in zip(steps, steps[1:]):
        if (previous.to, current.to) in {("BLUEPRINTED", "APPROVED"), ("SANDBOX_TESTED", "SANDBOX_CERTIFIED")}:
            if current.created_at <= certified.created_at:
                wait += timeline.seconds_between(previous.created_at, current.created_at)
    total = timeline.seconds_between(statement.created_at, certified.created_at)
    return composite("AUTO-03", "seconds", {"excluding_human_wait": total - wait, "human_wait": wait})


def _auto04(records: ScenarioRecords) -> Metric:
    candidates = {item.candidate_id for item in records.of(CandidateIteration)}
    jobs = timeline.jobs(records)
    statuses = records.of(MissionStatusView)
    if not candidates or not jobs or not statuses:
        return missing("AUTO-04", "count", "candidate iterations, jobs or the mission status are not in the records")
    # A later status read of a mission holds everything an earlier one did.
    escalated: dict[str, int] = {}
    for status in statuses:
        count = sum(item.state == "ESCALATED" for item in status.interventions)
        escalated[status.mission_id] = max(count, escalated.get(status.mission_id, 0))
    value = {
        "iterations": len(candidates),
        "repair_attempts": sum(versions[-1].attempt - 1 for versions in jobs),
        "escalations": sum(escalated.values()),
        "avoided_trivial_approvals": records.observations.avoided_trivial_approvals,
    }
    return composite("AUTO-04", "count", value)


def _champion(records: ScenarioRecords) -> str | None:
    missions = sorted(records.of(MissionRecord), key=lambda m: (m.created_at, m.mission_id))
    return missions[-1].champion_candidate_id if missions else None


def _auto05(records: ScenarioRecords) -> Metric:
    """Criteria of the champion verdict; without a mission, of the only recorded verdict."""
    champion = _champion(records)
    verdicts = records.of(ScenarioEvaluationVerdict)
    chosen = [v for v in verdicts if v.candidate_id == champion] if champion else verdicts
    if len({v.run_id for v in chosen}) != 1:
        return missing("AUTO-05", _BP, "no single final verdict is identified")
    verdict = chosen[0]
    report = next(
        (r for r in records.of(ScenarioEvaluationReport) if r.verdict_digest == verdict.canonical_digest), None
    )
    if report is None:
        return missing("AUTO-05", _BP, "safety failures cannot be read: no evaluation report for the verdict")
    passed = sum(item.result == "PASS" for item in verdict.criteria)
    safety = sum(
        case.result in ("FAIL", "BLOCKED_POLICY") and (case.kind == "SECURITY" or case.failure_class == "SAFETY")
        for case in report.cases
    )
    value = {
        "pass_rate_bp": passed * 10000 // len(verdict.criteria),
        "passed": passed,
        "total": len(verdict.criteria),
        "safety_failures": safety,
    }
    return composite("AUTO-05", _BP, value, verdict.canonical_digest)


def _pass_rate(records: ScenarioRecords, candidate_id: str) -> int | None:
    reports = sorted(
        (r for r in records.of(ScenarioEvaluationReport) if r.candidate_id == candidate_id), key=lambda r: r.created_at
    )
    if not reports or not reports[-1].cases:
        return None
    return sum(case.result == "PASS" for case in reports[-1].cases) * 10000 // len(reports[-1].cases)


def _candidate_cost(records: ScenarioRecords, candidate_id: str) -> tuple[int, str] | None:
    entries = [e for e in records.observations.usage or () if e.candidate_id == candidate_id]
    currencies = {e.currency for e in entries}
    if not entries or any(e.cost_minor is None for e in entries) or None in currencies or len(currencies) != 1:
        return None
    return sum(e.cost_minor or 0 for e in entries), str(currencies.pop())


def _auto06(records: ScenarioRecords) -> Metric:
    reports = sorted(records.of(CandidateComparisonReport), key=lambda r: r.created_at)
    replaced = [r for r in reports if r.decision == "CHAMPION_REPLACED"]
    if not replaced or replaced[-1].champion_before is None or replaced[-1].champion_after is None:
        return missing("AUTO-06", _BP, "no champion replaced a prior champion")
    report = replaced[-1]
    before, after = str(report.champion_before), str(report.champion_after)
    rates = _pass_rate(records, before), _pass_rate(records, after)
    costs = _candidate_cost(records, before), _candidate_cost(records, after)
    if rates[0] is None or rates[1] is None:
        return missing("AUTO-06", _BP, "a champion has no evaluation report")
    if costs[0] is None or costs[1] is None or costs[0][1] != costs[1][1]:
        return missing("AUTO-06", _BP, "cost non-regression was not observed in one currency")
    finding = next((f for f in report.findings if f.candidate_id == after), None)
    if finding is None:
        return missing("AUTO-06", _BP, "no finding for the new champion")
    value = {
        "pass_rate_delta_bp": rates[1] - rates[0],
        "cost_delta_minor": costs[1][0] - costs[0][0],
        "currency": costs[1][1],
        "security_non_regression": not _REGRESSIONS & set(finding.reasons),
    }
    return composite("AUTO-06", _BP, value, report.canonical_digest)


def _auto07(records: ScenarioRecords) -> Metric:
    usage = records.observations.usage or ()
    attributed = [e for e in usage if e.candidate_id]
    if not attributed or any(e.cost_minor is None or e.currency is None for e in attributed):
        return missing("AUTO-07", "minor_units", "no usage with cost and currency is attributed to candidates")
    rows: dict[tuple[str, str, str, str], list[int]] = {}
    for entry in attributed:
        key = (str(entry.candidate_id), entry.backend or "", entry.model or "", str(entry.currency))
        total = rows.setdefault(key, [0, 0])
        total[0] += entry.tokens
        total[1] += entry.cost_minor or 0
    value = [
        {"candidate_id": k[0], "backend": k[1], "model": k[2], "currency": k[3], "tokens": v[0], "cost_minor": v[1]}
        for k, v in sorted(rows.items())
    ]
    return composite("AUTO-07", "minor_units", value)


def _auto08(records: ScenarioRecords) -> Metric:
    log = records.observations.human_time
    accepted = timeline.first_transition_to(records, "SANDBOX_CERTIFIED")
    if not log or accepted is None:
        return missing("AUTO-08", "minutes", "no recorded human working time or no accepted POC")
    kinds = {
        kind: sum(t.minutes for t in log if t.kind == kind) for kind in ("APPROVAL", "IMPLEMENTATION", "ANSWERING")
    }
    return composite("AUTO-08", "minutes", {"total": sum(kinds.values()), **kinds})


def _auto09(records: ScenarioRecords) -> Metric:
    trials = records.observations.crash_trials
    if not trials:
        return missing("AUTO-09", _BP, "no forced crash was observed")
    value = {
        "recovery_bp": sum(t.recovered for t in trials) * 10000 // len(trials),
        "trials": len(trials),
        "duplicate_effects": sum(t.duplicate_effects for t in trials),
    }
    return composite("AUTO-09", _BP, value)


def _auto11(records: ScenarioRecords) -> Metric:
    digests = {i.blueprint_digest for i in records.of(CandidateIteration) if i.blueprint_digest}
    blueprints = [b for b in records.of(c.ScenarioBlueprint) if b.canonical_digest in digests]
    if not digests or len(blueprints) != len(digests):
        return missing("AUTO-11", _BP, "candidate blueprints are not all in the records")
    counts = [reuse_counts(blueprint) for blueprint in blueprints]
    reused, total = sum(r for r, _ in counts), sum(t for _, t in counts)
    return measured("AUTO-11", _BP, reused * 10000 // total, *sorted(str(d) for d in digests))


def _auto12(records: ScenarioRecords) -> Metric:
    observed = records.observations.commercial
    if not observed:
        return missing("AUTO-12", _BP, "no real customer observation exists")
    if not all(item.real_customer for item in observed):
        return missing("AUTO-12", _BP, "only real customer observations count")
    value = {
        "proposals": len(observed),
        "paid_poc_bp": sum(i.converted_to_paid_poc for i in observed) * 10000 // len(observed),
        "production_bp": sum(i.converted_to_production for i in observed) * 10000 // len(observed),
    }
    return composite("AUTO-12", _BP, value, *(item.observation_ref for item in observed))


def measure_autonomy(records: ScenarioRecords, context: RunContext) -> tuple[Metric, ...]:
    """AUTO-10 compares two sets, so it is produced by ``report.auto10`` only."""
    return (
        _auto01(records),
        _auto02(records, context),
        _auto03(records),
        _auto04(records),
        _auto05(records),
        _auto06(records),
        _auto07(records),
        _auto08(records),
        _auto09(records),
        _auto11(records),
        _auto12(records),
    )
