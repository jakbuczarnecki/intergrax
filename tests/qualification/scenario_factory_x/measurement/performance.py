# © Artur Czarnecki. All rights reserved.

"""M-1..M-8 by the formulas of design/SFX_METRICS.md, per scenario (M-9 is in ``usability``)."""

from __future__ import annotations

from collections.abc import Sequence

from agents.scenario_factory import contracts as c

from . import timeline
from .generalization import conformance_status, reuse_counts
from .records import ScenarioRecords
from .values import (
    INSUFFICIENT_SAMPLES,
    MIN_PERCENTILE_SAMPLES,
    Metric,
    RunContext,
    composite,
    measured,
    missing,
    sampled,
)

_BP = "basis_points"


def _m1(records: ScenarioRecords) -> tuple[Metric, Metric]:
    statement = timeline.first_version(records, c.BusinessProblemStatement)
    tested = timeline.first_transition_to(records, "SANDBOX_TESTED")
    if statement is None or tested is None:
        business = missing("M-1.business", "seconds", "no problem statement or no SANDBOX_TESTED transition")
    else:
        value = timeline.seconds_between(statement.created_at, tested.created_at)
        business = measured("M-1.business", "seconds", value, statement.canonical_digest, tested.canonical_digest)
    session = timeline.first_version(records, c.SfxSessionState)
    built = timeline.first_transition_to(records, "BUILT")
    if session is None or session.door not in ("IDE", "CLI") or built is None:
        engineer = missing("M-1.engineer", "seconds", "no IDE or CLI session or no BUILT transition")
    else:
        value = timeline.seconds_between(session.created_at, built.created_at)
        engineer = measured("M-1.engineer", "seconds", value, session.canonical_digest, built.canonical_digest)
    return business, engineer


def _m2(records: ScenarioRecords) -> tuple[Metric, Metric]:
    specification = timeline.first_passing_specification(records)
    if specification is None:
        reason = "no specification version is recorded as passing validation"
        return missing("M-2.turns", "count", reason), missing("M-2.inferred", _BP, reason)
    digest = specification.discovery_record_ref.canonical_digest
    discovery = next((d for d in records.of(c.DiscoveryRecord) if d.canonical_digest == digest), None)
    if discovery is None:
        turns = missing("M-2.turns", "count", "the discovery record of that version is not in the records")
    else:
        turns = measured("M-2.turns", "count", len(discovery.turns), discovery.canonical_digest)
    provenance = specification.field_provenance
    if not provenance:
        return turns, missing("M-2.inferred", _BP, "the specification records no field provenance")
    inferred = sum(value == "INFERRED" for value in provenance.values())
    share = inferred * 10000 // len(provenance)
    return turns, measured("M-2.inferred", _BP, share, specification.canonical_digest)


def _m3(records: ScenarioRecords) -> Metric:
    blueprint = timeline.approved_blueprint(records)
    if blueprint is None:
        return missing("M-3", "bindings", "no approved blueprint")
    reused, total = reuse_counts(blueprint)
    return composite("M-3", "bindings", {"reused": reused, "bindings": total}, blueprint.canonical_digest)


def _m4(records: ScenarioRecords, context: RunContext) -> Metric:
    for versions in timeline.jobs(records):
        job = versions[-1]
        if job.job_state != "SUCCEEDED" or conformance_status(records, job) != "PASS":
            continue
        digest = job.handoff_request_ref.canonical_digest
        request = next((r for r in records.of(c.EngineeringHandoffRequest) if r.canonical_digest == digest), None)
        built = timeline.first_transition_to(records, "BUILT")
        if request is None or built is None:
            return missing("M-4", "seconds", "handoff request or BUILT transition not recorded")
        if request.mode != context.engineering_mode or job.mode != context.engineering_mode:
            return missing("M-4", "seconds", "the job belongs to another engineering mode than the run")
        value = timeline.seconds_between(request.created_at, built.created_at)
        return measured("M-4", "seconds", value, request.canonical_digest, job.canonical_digest)
    return missing("M-4", "seconds", "no job is SUCCEEDED with ARCHITECTURE_CONFORMANCE PASS")


def _m5(records: ScenarioRecords) -> tuple[Metric, ...]:
    scores = records.observations.quality_scores
    runs = {report.run_id for report in records.of(c.ScenarioRunReport)}
    if not scores:
        return (missing("M-5", _BP, "no eval score is referenced from a run report"),)
    if any(score.run_id not in runs for score in scores):
        return (missing("M-5", _BP, "an eval score names a run that has no run report"),)
    names = sorted({score.metric for score in scores})
    return tuple(
        sampled(f"M-5.{name}", _BP, [s.value_bp for s in scores if s.metric == name], *sorted(runs)) for name in names
    )


def _cases_run(report: c.ScenarioRunReport) -> int:
    return sum(result.status != "SKIPPED" for result in report.test_results)


def _product_values(metric_id: str, unit: str, found: Sequence[tuple[int, str]], reason: str) -> Metric:
    """The product's own number of one run as it is; several runs as their distribution."""
    if not found:
        return missing(metric_id, unit, reason)
    digests = [digest for _, digest in found]
    if len(found) == 1:
        return measured(metric_id, unit, found[0][0], *digests)
    return sampled(metric_id, unit, [value for value, _ in found], *digests)


def _m6(records: ScenarioRecords) -> tuple[Metric, ...]:
    reports = records.of(c.ScenarioRunReport)
    values: list[Metric] = []
    for name, read in (
        ("M-6.p50", lambda m: m.latency_p50_ms),
        ("M-6.p95", lambda m: m.latency_p95_ms),
    ):
        timed = [r for r in reports if read(r.measurements) is not None]
        found = [(read(r.measurements), r.canonical_digest) for r in timed if _cases_run(r) >= MIN_PERCENTILE_SAMPLES]
        reason = (
            f"{INSUFFICIENT_SAMPLES}: fewer than {MIN_PERCENTILE_SAMPLES} cases in every timed run"
            if timed
            else "no run report holds a latency"
        )
        values.append(_product_values(name, "milliseconds", found, reason))
    throughput = [
        (r.measurements.throughput_per_minute, r.canonical_digest)
        for r in reports
        if r.measurements.throughput_per_minute is not None
    ]
    values.append(_product_values("M-6.throughput", "cases_per_minute", throughput, "no run report holds a throughput"))
    return tuple(values)


def _m7(records: ScenarioRecords) -> tuple[Metric, ...]:
    reports = records.of(c.ScenarioRunReport)
    tokens = [r.measurements.tokens_total for r in reports]
    cases = sum(len(r.test_results) for r in reports)
    values: list[Metric] = []
    if not reports or None in tokens:
        reason = "no run report, or a run without recorded tokens"
        values += [missing("M-7.tokens_per_run", "tokens", reason), missing("M-7.tokens_per_case", "tokens", reason)]
    else:
        total = sum(value for value in tokens if value is not None)
        values.append(sampled("M-7.tokens_per_run", "tokens", [v for v in tokens if v is not None]))
        values.append(
            measured("M-7.tokens_per_case", "tokens", total / cases)
            if cases
            else missing("M-7.tokens_per_case", "tokens", "no case was run")
        )
    costs = [r.measurements.cost_minor_units for r in reports]
    currencies = {r.measurements.currency for r in reports}
    cap = records.observations.budget_cap_minor
    if not reports or None in costs or None in currencies or len(currencies) != 1:
        reason = "cost or one single currency is not recorded for every run"
        values.append(missing("M-7.cost_per_run", "minor_units", reason))
        values.append(missing("M-7.cap_adherence", _BP, reason))
        return tuple(values)
    known = [cost for cost in costs if cost is not None]
    currency = currencies.pop()
    values.append(sampled(f"M-7.cost_per_run.{currency}", "minor_units", known))
    values.append(
        missing("M-7.cap_adherence", _BP, "no budget cap is recorded")
        if cap is None
        else measured("M-7.cap_adherence", _BP, sum(cost <= cap for cost in known) * 10000 // len(known))
    )
    return tuple(values)


def _m8(records: ScenarioRecords) -> tuple[Metric, Metric]:
    operations = records.observations.operations
    retried = [op for op in operations or () if op.attempts > 1]
    if operations is None:
        retry = missing("M-8.retry_success", _BP, "operation attempts were not observed")
    elif not retried:
        retry = missing("M-8.retry_success", _BP, "no operation was retried")
    else:
        rate = sum(op.succeeded for op in retried) * 10000 // len(retried)
        retry = measured("M-8.retry_success", _BP, rate)
    effects = records.observations.side_effects
    if effects is None:
        return retry, missing("M-8.idempotency_violations", "count", "side effects were not observed")
    by_key: dict[str, set[str]] = {}
    for effect in effects:
        by_key.setdefault(effect.idempotency_key, set()).add(effect.effect_digest)
    violations = sum(len(digests) - 1 for digests in by_key.values())
    return retry, measured("M-8.idempotency_violations", "count", violations)


def measure_performance(records: ScenarioRecords, context: RunContext) -> tuple[Metric, ...]:
    return (
        *_m1(records),
        *_m2(records),
        _m3(records),
        _m4(records, context),
        *_m5(records),
        *_m6(records),
        *_m7(records),
        *_m8(records),
    )
