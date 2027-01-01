# © Artur Czarnecki. All rights reserved.

"""Read one run of a comparison record: its outcome and its measures beside the hand-built ones."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .errors import RegenerationRefusalCode, RegenerationRefused
from .records import GenerationRun, Measurement, RegenerationComparisonRecord

Outcome = Literal["NOT_FINISHED", "NOT_JUDGED", "MEETS_CRITERIA", "DOES_NOT_MEET_CRITERIA"]


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    measure_id: str
    generated: Measurement
    hand_built: Measurement
    #: Generated minus hand-built, or ``None``: not compared (a side not recorded, or another unit).
    difference: int | None


def find_run(record: RegenerationComparisonRecord, run_id: str) -> GenerationRun:
    for run in record.runs:
        if run.run_id == run_id:
            return run
    raise RegenerationRefused(
        RegenerationRefusalCode.UNKNOWN_RUN, f"{record.scenario_id}: no generating run {run_id!r}; start it first"
    )


def outcome(record: RegenerationComparisonRecord, run_id: str) -> Outcome:
    run = find_run(record, run_id)
    if run.finished_at is None:
        return "NOT_FINISHED"
    if run.judged_by is None:
        return "NOT_JUDGED"
    return "MEETS_CRITERIA" if all(item.result == "PASS" for item in run.results) else "DOES_NOT_MEET_CRITERIA"


def unrecorded_measures(record: RegenerationComparisonRecord, run_id: str) -> tuple[str, ...]:
    """Measures of the generation that were not recorded; before the run ends this is every one."""
    run = find_run(record, run_id)
    if run.finished_at is None:
        base = (item.measure_id for item in record.frozen.hand_built)
        return tuple(sorted({*base, *(item.measure_id for item in record.frozen.measures)}))
    return tuple(item.measure_id for item in run.measures if item.status == "NOT_RECORDED")


def compare(record: RegenerationComparisonRecord, run_id: str) -> tuple[ComparisonRow, ...]:
    run = find_run(record, run_id)
    hand_built = {item.measure_id: item for item in record.frozen.hand_built}
    rows: list[ComparisonRow] = []
    for measure in run.measures:
        other = hand_built.get(measure.measure_id, Measurement.not_recorded(measure.measure_id))
        difference = None
        if measure.value is not None and other.value is not None and measure.unit == other.unit:
            difference = measure.value - other.value
        rows.append(ComparisonRow(measure.measure_id, measure, other, difference))
    return tuple(rows)
