# © Artur Czarnecki. All rights reserved.

"""Value report (CON-10) and commercial handoff, built from recorded runs only.

A run counts as value only when its recorded business verdict and every case are ``PASS``;
a technical success alone never does.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from ..canonical import canonical_json_bytes, parse_json_strict
from ..contracts import Assumption, PrincipalRef, ScenarioRunReport, ScenarioValueReport
from ..evaluation import VERDICT_KIND, ScenarioEvaluationVerdict, evaluation_artifact_id
from ..execution.recorded import run_artifact_id
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import SANDBOX_RUN_KIND, VALUE_REPORT_KIND, require_scenario_artifact
from ..proof_level import require_proven
from ..reporting.reporter import record_source
from ..services.errors import SfxError
from .contracts import (
    PRODUCTION_STATEMENT,
    CommercialHandoff,
    DeclaredMoney,
    DeclaredNumber,
    DeclaredShare,
    HandoffRequest,
    RunInput,
    ShownRun,
    SourcedNumber,
    ValueRequest,
)
from .limits import require_within_pilot_limits
from .model import (
    CASES,
    HOURLY,
    MINUTES,
    ONE_OFF,
    RUN_COST,
    SHARE,
    Estimate,
    ValueInput,
    calculate,
    missing_inputs,
    sourced_numbers,
)

_RUN_REFS = "run_report_refs"


class BusinessMeasurementReader(Protocol):
    """Owner of recorded business measurements; none exists in the platform yet."""

    def read(self, scope: SfxScope, reference: str) -> int | None: ...


@dataclass(frozen=True, slots=True)
class RecordedRun:
    report: ScenarioRunReport
    verdict: ScenarioEvaluationVerdict

    @property
    def business_passed(self) -> bool:
        return (
            self.report.outcome == "SUCCEEDED"
            and self.verdict.overall == "PASS"
            and bool(self.report.test_results)
            and all(test.status == "PASS" for test in self.report.test_results)
        )


@dataclass(frozen=True, slots=True)
class ValueOutcome:
    """Either a recorded report with its sourced numbers, or the reasons for none."""

    report: ScenarioValueReport | None
    numbers: tuple[SourcedNumber, ...]
    reasons: tuple[str, ...]


def _content(report: ScenarioValueReport) -> dict[str, Any]:
    return report.model_dump(exclude={"version", "created_at", "canonical_digest"})


class ScenarioValueService:
    def __init__(self, *, records: SfxArtifactStore, measurements: BusinessMeasurementReader | None = None) -> None:
        self._records = records
        self._measurements = measurements

    def estimate(
        self, scope: SfxScope, request: ValueRequest, *, created_by: PrincipalRef, created_at: datetime
    ) -> ValueOutcome:
        """Record CON-10, or record nothing and say why; ``created_at`` is the time of the server.

        The same person with the same inputs again gets the report already stored.
        """
        scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
        request.verify_digest()
        runs = self._runs(scope, request.scenario_id, request.runs)
        reasons = [
            f"run {run.report.run_id}: the business result is not PASS" for run in runs if not run.business_passed
        ]
        inputs, currency = self._inputs(scope, request, runs)
        reasons.extend(missing_inputs(inputs))
        if reasons or currency is None:
            return ValueOutcome(None, (), tuple(reasons))
        estimate = calculate(inputs)
        artifact_id = sfx_artifact_id(request.scenario_id, VALUE_REPORT_KIND)
        report = ScenarioValueReport.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=runs[0].report.work_item_id,
            scenario_id=request.scenario_id,
            artifact_id=artifact_id,
            version=self._records.current_version_number(scope, artifact_id) + 1,
            created_at=created_at.isoformat(),
            created_by=created_by,
            run_report_refs=tuple(run.run_report_ref for run in request.runs),
            currency=currency,
            assumptions=tuple(_assumption(name, item) for name, item in inputs.items()),
            baseline={
                "manual_minutes_per_case": inputs[MINUTES].value,
                "cases_per_month": inputs[CASES].value,
                "cost_per_hour_minor_units": inputs[HOURLY].value,
            },
            projected={
                "automated_share_bp": inputs[SHARE].value,
                "run_cost_per_case_minor_units": inputs[RUN_COST].value,
            },
            estimate={
                "savings_per_month_minor_units": estimate.savings_per_month_minor_units,
                "payback_months": estimate.payback_months,
            },
            basis=estimate.basis,
        )
        current = self._records.current(scope, artifact_id, ScenarioValueReport)
        if current is not None and _content(current) == _content(report):
            report = current
        else:
            require_proven(report.SCHEMA_ID, report.model_dump(mode="json", by_alias=True))
            # The owner path of the kind, so it stays valid once the kind is reserved.
            self._records.append_envelope(scope, report)
        numbers = sourced_numbers(
            inputs,
            estimate,
            currency=currency,
            run_sources=_sources(runs),
            record_sources=(record_source(report),),
        )
        missing = (estimate.payback_reason,) if estimate.payback_reason else ()
        return ValueOutcome(report, numbers, missing)

    def handoff(self, scope: SfxScope, request: HandoffRequest) -> CommercialHandoff:
        """Derive the delivery briefing; refused outside the commercial pilot limits."""
        scope.require(tenant_id=request.tenant_id, workspace_id=request.workspace_id)
        request.verify_digest()
        require_within_pilot_limits(request.pilot_terms)
        runs = self._runs(scope, request.scenario_id, request.runs)
        statement, numbers, basis = self._value(scope, request, runs)
        briefing = CommercialHandoff.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=request.scenario_id,
            authority_level="L2",
            environment_profile="LAB",
            shown=tuple(_shown(run) for run in runs),
            value_report_ref=request.value_report_ref,
            value_statement=statement,
            value_numbers=numbers,
            open_conditions=_open_conditions(runs, basis, self._not_shown(scope, request.scenario_id, runs)),
            production_statement=PRODUCTION_STATEMENT,
            is_production_commitment=False,
        )
        require_proven(briefing.SCHEMA_ID, briefing.model_dump(mode="json", by_alias=True))
        return briefing

    def _not_shown(self, scope: SfxScope, scenario_id: str, runs: tuple[RecordedRun, ...]) -> int:
        """How many recorded sandbox runs the briefing leaves out."""
        shown = {run_artifact_id(scenario_id, run.report.run_id) for run in runs}
        recorded = {
            artifact_id
            for artifact_id in self._records.scenario_artifact_ids(scope, scenario_id)
            if require_scenario_artifact(scenario_id, artifact_id) == SANDBOX_RUN_KIND
        }
        return len(recorded - shown)

    def _value(
        self, scope: SfxScope, request: HandoffRequest, runs: tuple[RecordedRun, ...]
    ) -> tuple[str, tuple[SourcedNumber, ...], str | None]:
        ref = request.value_report_ref
        if ref is None:
            return "No value estimate is recorded for this delivery.", (), None
        if ref.schema_id != ScenarioValueReport.SCHEMA_ID:
            raise SfxError("sfx.value.reference", "not a value report reference")
        self._records.require_reference(scope, request.scenario_id, ref)
        report = self._records.get(scope, ref.artifact_id, ref.version, ScenarioValueReport)
        if report is None:
            raise SfxError("sfx.value.record_missing", "the value report is not in scope")
        if self._records.current_version_number(scope, ref.artifact_id) != ref.version:
            raise SfxError("sfx.value.superseded", "a newer value report replaced this one")
        shown = sorted(run.run_report_ref.canonical_digest for run in request.runs)
        if sorted(item.canonical_digest for item in report.run_report_refs) != shown:
            raise SfxError("sfx.value.foreign_runs", "the value report was computed from other runs")
        if not all(run.business_passed for run in runs):
            raise SfxError("sfx.value.business_failed", "a failed business result supports no value claim")
        inputs = {item.assumption_id: _input(item) for item in report.assumptions}
        estimate = calculate(inputs)
        if not _agrees(report, inputs, estimate):
            raise SfxError("sfx.value.inconsistent", "the value report does not follow from its own inputs")
        numbers = sourced_numbers(
            inputs,
            estimate,
            currency=report.currency,
            run_sources=_sources(runs),
            record_sources=(record_source(report),),
        )
        kind = "Measured value" if report.basis == "MEASURED" else "Estimated value, not a measured result"
        saving = (
            "the stated inputs show a monthly saving"
            if estimate.savings_per_month_minor_units > 0
            else "the stated inputs show no saving"
        )
        return f"{kind}: {saving} ({report.currency} minor units).", numbers, report.basis

    def _runs(self, scope: SfxScope, scenario_id: str, wanted: tuple[RunInput, ...]) -> tuple[RecordedRun, ...]:
        runs: list[RecordedRun] = []
        for item in wanted:
            ref = item.run_report_ref
            if ref.schema_id != ScenarioRunReport.SCHEMA_ID:
                raise SfxError("sfx.value.reference", "not a run report reference")
            self._records.require_reference(scope, scenario_id, ref)
            report = self._records.get(scope, ref.artifact_id, ref.version, ScenarioRunReport)
            if report is None or report.scenario_id != scenario_id:
                raise SfxError("sfx.value.foreign_run", "the run report is not of this scenario")
            verdict = self._records.current(
                scope,
                evaluation_artifact_id(scenario_id, VERDICT_KIND, item.mission_id, item.candidate_id, report.run_id),
                ScenarioEvaluationVerdict,
            )
            if verdict is None or record_source(verdict.verify_digest()) not in report.evidence_refs:
                raise SfxError("sfx.value.foreign_run", "the run report does not rest on the recorded verdict")
            runs.append(RecordedRun(report, verdict))
        if len({run.report.run_id for run in runs}) != len(runs):
            raise SfxError("sfx.value.duplicate_run", "a run is counted twice")
        if len({run.report.work_item_id for run in runs}) != 1:
            raise SfxError("sfx.value.foreign_run", "the runs belong to different work items")
        return tuple(runs)

    def _inputs(
        self, scope: SfxScope, request: ValueRequest, runs: tuple[RecordedRun, ...]
    ) -> tuple[dict[str, ValueInput], str | None]:
        """Declared and recorded inputs; the currency of the hourly cost rules all money."""
        hourly = request.cost_per_hour
        currency = None if hourly is None else hourly.currency
        money = (request.run_cost_per_case, request.one_off_cost)
        currencies = {item.currency for item in money if item is not None}
        currencies.update(
            run.report.measurements.currency for run in runs if run.report.measurements.currency is not None
        )
        if currency is not None:
            currencies.add(currency)
        if len(currencies) > 1:
            raise SfxError("sfx.value.currency", "the amounts are in different currencies")

        declared: tuple[tuple[str, str, DeclaredNumber | DeclaredShare | DeclaredMoney | None, str], ...] = (
            (MINUTES, "manual_minutes_per_case", request.manual_minutes_per_case, "minutes per case"),
            (CASES, "cases_per_month", request.cases_per_month, "cases per month"),
            (HOURLY, "cost_per_hour", hourly, f"{currency} minor units per hour"),
            (SHARE, "automated_share_bp", request.automated_share_bp, "basis points"),
            (RUN_COST, "run_cost_per_case", request.run_cost_per_case, f"{currency} minor units per case"),
            (ONE_OFF, "one_off_cost", request.one_off_cost, f"{currency} minor units"),
        )
        inputs: dict[str, ValueInput] = {}
        for name, member, item, unit in declared:
            if item is None:
                continue
            if item.source == "MEASURED":
                recorded = None if self._measurements is None else self._measurements.read(scope, item.reference)
                if recorded != item.value:
                    raise SfxError(
                        "sfx.value.not_measured", "no recorded measurement supports the value", pointer=f"/{member}"
                    )
            inputs[name] = ValueInput(item.value, unit, item.source, item.reference)
        if RUN_COST not in inputs:
            recorded_cost = _recorded_run_cost(runs, currency)
            if recorded_cost is not None:
                inputs[RUN_COST] = recorded_cost
        return inputs, currency


def _recorded_run_cost(runs: tuple[RecordedRun, ...], currency: str | None) -> ValueInput | None:
    """Cost per executed case; ``None`` unless every run records cost, currency and cases."""
    total = 0
    cases = 0
    for run in runs:
        measured = run.report.measurements
        executed = sum(1 for test in run.report.test_results if test.status != "SKIPPED")
        if measured.cost_minor_units is None or measured.currency is None or executed == 0:
            return None
        total += measured.cost_minor_units
        cases += executed
    return ValueInput(
        -(-total // cases),
        f"{currency} minor units per case",
        "MEASURED",
        _RUN_REFS,
        (("cost_minor_units_total", total), ("executed_cases", cases)),
    )


def _assumption(name: str, item: ValueInput) -> Assumption:
    statement = {
        "value": item.value,
        "unit": item.unit,
        "reference": item.reference,
        "derived_from": dict(item.derived_from),
    }
    return Assumption(assumption_id=name, statement=canonical_json_bytes(statement).decode(), source=item.source)


def _input(assumption: Assumption) -> ValueInput:
    try:
        data = parse_json_strict(assumption.statement.encode())
        return ValueInput(
            int(data["value"]),
            str(data["unit"]),
            assumption.source,
            str(data["reference"]),
            tuple(sorted((key, int(value)) for key, value in data["derived_from"].items())),
        )
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise SfxError("sfx.value.inconsistent", "an assumption was not written by the value model") from error


def _agrees(report: ScenarioValueReport, inputs: dict[str, ValueInput], estimate: Estimate) -> bool:
    stated = (
        report.baseline.manual_minutes_per_case,
        report.baseline.cases_per_month,
        report.baseline.cost_per_hour_minor_units,
        report.projected.automated_share_bp,
        report.projected.run_cost_per_case_minor_units,
        report.estimate.savings_per_month_minor_units,
        report.estimate.payback_months,
        report.basis,
    )
    return stated == (
        inputs[MINUTES].value,
        inputs[CASES].value,
        inputs[HOURLY].value,
        inputs[SHARE].value,
        inputs[RUN_COST].value,
        estimate.savings_per_month_minor_units,
        estimate.payback_months,
        estimate.basis,
    )


def _sources(runs: tuple[RecordedRun, ...]) -> tuple[str, ...]:
    return tuple(sorted(record_source(run.report) for run in runs))


def _shown(run: RecordedRun) -> ShownRun:
    statuses = [test.status for test in run.report.test_results]
    numbers = tuple(
        SourcedNumber(
            name=f"cases_{status.lower()}",
            value=str(statuses.count(status)),
            unit="test cases",
            formula=f"count(test_results.status == {status})",
            inputs=(),
            sources=(record_source(run.report), record_source(run.verdict)),
        )
        for status in ("PASS", "FAIL", "SKIPPED", "ERROR")
    )
    return ShownRun(
        package=run.report.package,
        run_id=run.report.run_id,
        technical_outcome=run.report.outcome,
        business_verdict=run.verdict.overall,
        numbers=numbers,
    )


def _open_conditions(runs: tuple[RecordedRun, ...], basis: str | None, not_shown: int) -> tuple[str, ...]:
    conditions = [
        "Production qualification, security and data approvals are not done; they belong to separate work.",
        "The runs were made in a LAB sandbox; behaviour on client systems and client data is not shown.",
        "The run report does not state whether the package is a scaffold or a proof of concept; confirm it.",
    ]
    conditions.extend(
        f"Run {run.report.run_id} does not pass the business evaluation; no value is claimed for it."
        for run in runs
        if not run.business_passed
    )
    if not_shown:
        conditions.append(f"Recorded sandbox runs of this scenario that are not shown here: {not_shown}.")
    if basis is None:
        conditions.append("The value of the solution is not estimated.")
    elif basis == "ESTIMATE":
        conditions.append("The value estimate has to be confirmed by measurement.")
    return tuple(conditions)


def render_handoff(handoff: CommercialHandoff) -> str:
    """Plain text of the briefing, with the sources next to every number."""
    require_proven(handoff.SCHEMA_ID, handoff.model_dump(mode="json", by_alias=True))

    def line(number: SourcedNumber) -> str:
        return f"- {number.name}: {number.value} {number.unit} [{'; '.join(number.sources)}]"

    lines = [f"Delivery briefing: {handoff.scenario_id}", "", "Built and shown (L2 sandbox, LAB):"]
    for run in handoff.shown:
        lines.append(
            f"{run.package.package_id} {run.package.package_version}, run {run.run_id}: "
            f"technical {run.technical_outcome}, business {run.business_verdict}"
        )
        lines.extend(line(number) for number in run.numbers)
    lines += ["", "Value:", handoff.value_statement, *(line(number) for number in handoff.value_numbers)]
    lines += ["", "Open conditions:", *(f"- {item}" for item in handoff.open_conditions)]
    lines += ["", "Production:", handoff.production_statement]
    return "\n".join(lines) + "\n"
