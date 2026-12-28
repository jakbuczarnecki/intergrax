# © Artur Czarnecki. All rights reserved.

"""G-1..G-5 by the formulas of design/SFX_METRICS.md, per scenario."""

from __future__ import annotations

from agents.scenario_factory import contracts as c
from agents.scenario_factory.specification.validation_record import SpecificationValidationRecord

from . import timeline
from .records import ScenarioRecords
from .values import Metric, composite, measured, missing

_BP = "basis_points"
_HUMAN_WAIT = {("BLUEPRINTED", "APPROVED"), ("SANDBOX_TESTED", "SANDBOX_CERTIFIED")}


def reuse_counts(blueprint: c.ScenarioBlueprint) -> tuple[int, int]:
    reused = sum(b.resolution in timeline.REUSE_RESOLUTIONS for b in blueprint.capability_bindings)
    return reused, len(blueprint.capability_bindings)


def g1_reuse_ratio(records: ScenarioRecords) -> Metric:
    blueprint = timeline.approved_blueprint(records)
    if blueprint is None:
        return missing("G-1", _BP, "no approved blueprint is identified by a BLUEPRINTED to APPROVED transition")
    reused, total = reuse_counts(blueprint)
    return measured("G-1", _BP, reused * 10000 // total, blueprint.canonical_digest)


def g2_manual_interventions(records: ScenarioRecords) -> Metric:
    stream = timeline.events(records)
    if stream is None:
        return missing("G-2", "count", "the lifecycle stream is absent or incomplete")
    manual = [e for e in stream if e.actor.actor_kind == "HUMAN" and e.intervention_class == "MANUAL_EDIT"]
    if any(e.to == "SANDBOX_CERTIFIED" for e in stream):
        certified = records.observations.certified_tree_digest
        built = _generated_job(records)
        if certified is None or built is None or built.output is None:
            return missing("G-2", "count", "integrity rule: certified or generated tree digest not observed")
        unlogged = not any(e.event_kind == "ARTIFACT_REVISION" for e in manual)
        if certified != built.output.generated_tree_digest and unlogged:
            return missing("G-2", "count", "invalid: the certified tree changed without a logged ARTIFACT_REVISION")
    return measured("G-2", "count", len(manual), stream[-1].canonical_digest)


def _generated_job(records: ScenarioRecords) -> c.EngineeringJobRecord | None:
    """Final version of the first job that succeeded; its tree is the generated tree."""
    for versions in timeline.jobs(records):
        if versions[-1].job_state == "SUCCEEDED" and versions[-1].output is not None:
            return versions[-1]
    return None


def _rate(metric_id: str, passed: bool, source: str) -> Metric:
    return measured(metric_id, _BP, 10000 if passed else 0, source)


def _g3a(records: ScenarioRecords) -> Metric:
    """The first validation attempt of the scenario, also one whose draft was refused and not stored."""
    attempts = sorted(records.of(SpecificationValidationRecord), key=lambda verdict: verdict.version)
    if not attempts and timeline.first_version(records, c.BusinessScenarioSpecification) is None:
        return missing("G-3a", _BP, "the specification stage was not reached")
    if not attempts or attempts[0].version != 1:
        return missing("G-3a", _BP, "no validation verdict is recorded for the first attempt")
    return _rate("G-3a", attempts[0].result == "VALID", attempts[0].canonical_digest)


def _g3b(records: ScenarioRecords) -> Metric:
    blueprint = timeline.first_version(records, c.ScenarioBlueprint)
    if blueprint is None:
        return missing("G-3b", _BP, "the blueprint stage was not reached")
    digest = blueprint.resolution_report_ref.canonical_digest
    report = next((r for r in records.of(c.CapabilityResolutionReport) if r.canonical_digest == digest), None)
    if report is None:
        return missing("G-3b", _BP, "the resolution report of the first blueprint is not in the records")
    return _rate("G-3b", report.unresolved_count == 0, report.canonical_digest)


def _g3c(records: ScenarioRecords) -> Metric:
    ordered = timeline.jobs(records)
    if not ordered:
        return missing("G-3c", _BP, "the build stage was not reached")
    job = ordered[0][-1]
    if job.job_state in ("QUEUED", "RUNNING", "WAITING"):
        return missing("G-3c", _BP, "the first job has not finished")
    if job.job_state != "SUCCEEDED":
        return _rate("G-3c", False, job.canonical_digest)
    status = conformance_status(records, job)
    if status is None:
        return missing("G-3c", _BP, "no ARCHITECTURE_CONFORMANCE check is recorded for the first job")
    return _rate("G-3c", status == "PASS", job.canonical_digest)


def conformance_status(records: ScenarioRecords, job: c.EngineeringJobRecord) -> str | None:
    for record in records.of(c.ScenarioQualificationRecord):
        if record.engineering_job_ref.artifact_id != job.artifact_id:
            continue
        for check in record.checks:
            if check.check_id == "ARCHITECTURE_CONFORMANCE":
                return check.status
    return None


def _g3d(records: ScenarioRecords) -> Metric:
    reports = sorted(records.of(c.ScenarioRunReport), key=lambda report: report.started_at)
    if not reports:
        return missing("G-3d", _BP, "the sandbox test stage was not reached")
    first = reports[0]
    if not first.test_results:
        return missing("G-3d", _BP, "the first run report holds no test result")
    return _rate("G-3d", all(t.status == "PASS" for t in first.test_results), first.canonical_digest)


def g3_first_pass(records: ScenarioRecords) -> tuple[Metric, ...]:
    """Four rates, never collapsed. 10000 or 0 per scenario; the set rate is their mean."""
    return (_g3a(records), _g3b(records), _g3c(records), _g3d(records))


def g4_rework(records: ScenarioRecords) -> tuple[Metric, ...]:
    steps = timeline.transitions(records)
    if steps is None:
        loops = missing("G-4a", "count", "the lifecycle stream is absent or incomplete")
    else:
        count = sum((e.from_state, e.to) == ("SANDBOX_TESTED", "BLUEPRINTED") for e in steps)
        loops = measured("G-4a", "count", count, steps[-1].canonical_digest)
    return (loops, _g4b(records))


def _g4b(records: ScenarioRecords) -> Metric:
    diff, job = records.observations.tree_diff, _generated_job(records)
    if diff is None or job is None or job.output is None:
        return missing("G-4b", _BP, "no tree diff or no succeeded job with a generated tree")
    if diff.generated_tree_digest != job.output.generated_tree_digest:
        return missing("G-4b", _BP, "the diff was not taken from the generated tree of the first succeeded job")
    if diff.certified_tree_digest != records.observations.certified_tree_digest:
        return missing("G-4b", _BP, "the diff was not taken against the certified tree")
    changed = diff.added_lines + diff.deleted_lines
    return measured("G-4b", _BP, changed * 10000 // diff.generated_total_lines, job.canonical_digest)


def g5_time_and_cost(records: ScenarioRecords) -> tuple[Metric, ...]:
    steps = timeline.transitions(records)
    if steps is None or len(steps) < 2:
        return (missing("G-5.time", "seconds", "fewer than two transitions in a complete stream"),)
    elapsed: dict[str, float] = {}
    waits: dict[str, float] = {}
    for previous, current in zip(steps, steps[1:]):
        stage = f"{previous.to}-{current.to}"
        seconds = timeline.seconds_between(previous.created_at, current.created_at)
        elapsed[stage] = elapsed.get(stage, 0.0) + seconds
        if (previous.to, current.to) in _HUMAN_WAIT:
            waits[stage] = waits.get(stage, 0.0) + seconds
    source = steps[-1].canonical_digest
    values = [measured(f"G-5.elapsed.{stage}", "seconds", value, source) for stage, value in elapsed.items()]
    values += [measured(f"G-5.human_wait.{stage}", "seconds", value, source) for stage, value in waits.items()]
    return (*values, *_stage_cost(records, tuple(elapsed)))


def _stage_cost(records: ScenarioRecords, stages: tuple[str, ...]) -> list[Metric]:
    usage = records.observations.usage
    values: list[Metric] = []
    for stage in stages:
        entries = [entry for entry in usage or () if entry.stage == stage]
        tokens_id, cost_id = f"G-5.tokens.{stage}", f"G-5.cost.{stage}"
        if not entries:
            values.append(missing(tokens_id, "tokens", "no usage is attributed to this stage"))
            values.append(missing(cost_id, "minor_units", "no usage is attributed to this stage"))
            continue
        values.append(measured(tokens_id, "tokens", sum(entry.tokens for entry in entries)))
        currencies = {entry.currency for entry in entries}
        costs = [entry.cost_minor for entry in entries]
        if None in costs or None in currencies or len(currencies) != 1:
            values.append(missing(cost_id, "minor_units", "cost or one single ISO 4217 currency is not recorded"))
        else:
            total = sum(cost for cost in costs if cost is not None)
            values.append(composite(cost_id, "minor_units", {"amount": total, "currency": currencies.pop()}))
    return values


def measure_generalization(records: ScenarioRecords) -> tuple[Metric, ...]:
    return (
        g1_reuse_ratio(records),
        g2_manual_interventions(records),
        *g3_first_pass(records),
        *g4_rework(records),
        *g5_time_and_cost(records),
    )
