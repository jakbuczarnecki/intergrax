# © Artur Czarnecki. All rights reserved.

"""Deterministic business-readable text of a ``BusinessRunReport``."""

from __future__ import annotations

from agents.scenario_factory.execution import CaseObservation
from agents.scenario_factory.intake.masking import active_masker

from .reporter import BusinessRunReport
from .verify_bundle import LABEL


def _case_line(item: CaseObservation) -> str:
    line = f"- case `{item.case_id}`: {item.status}"
    if item.failure is None:
        return line
    codes = (item.failure.code, item.failure.detail_code)
    return f"{line} ({'; '.join(f'`{code}`' for code in codes if code is not None)})"


def render_markdown(report: BusinessRunReport) -> str:
    record = report.run_report
    lines = [f"# {LABEL}", ""]
    if report.result_label is not None:
        lines += [f"**{report.result_label}**", ""]
    lines += [
        f"Run `{record.run_id}` of scenario `{record.scenario_id}` (tenant `{record.tenant_id}`).",
        "",
        "## Business result (recorded evaluation)",
        "",
        f"Overall: **{report.verdict.overall}**",
        "",
        *(f"- criterion `{item.criterion_id}`: {item.result}" for item in report.verdict.criteria),
        "",
        "## Technical result (recorded run)",
        "",
        f"Code verdict: **{report.run_result.code_verdict}** (run outcome {record.outcome})",
        "",
        *(_case_line(item) for item in report.run_result.observations),
        "",
        "## Measurements",
        "",
        *(
            f"- {name}: {'not measured' if value is None else value}"
            for name, value in record.measurements.model_dump().items()
        ),
        "",
        "## Limitations",
        "",
        *(f"- {note}" for note in report.limitations),
        "",
        "## Facts and their evidence",
        "",
        *(f"- {fact.name} = {fact.value} [{'; '.join(fact.sources)}]" for fact in report.facts),
        "",
    ]
    return active_masker().mask("\n".join(lines), "REPORT")
