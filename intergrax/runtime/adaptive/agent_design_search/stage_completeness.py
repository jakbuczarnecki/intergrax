# © Artur Czarnecki. All rights reserved.

"""Completeness of the stage records of one search: a skipped mandatory stage is named (AHS-W2-06)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import AdasStage
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageProtocol,
    AdasStageRecord,
    AdasStageStatus,
)

# Stages a W2 search must complete before it may report a selection.
W2_COMPLETED_STAGES: tuple[AdasStage, ...] = (
    AdasStage.BASELINE_RESOLUTION,
    AdasStage.EXPERIENCE_RETRIEVAL,
    AdasStage.BASELINE_EXECUTION,
    AdasStage.CANDIDATE_PROPOSAL,
    AdasStage.CANDIDATE_VALIDATION,
    AdasStage.EXPERIMENTAL_EXECUTION,
    AdasStage.EVALUATION,
    AdasStage.SELECTION,
)
# Conditional W2 stages: not performing them is allowed, but must be recorded.
W2_RECORDED_STAGES: tuple[AdasStage, ...] = (AdasStage.COMPOSITION, AdasStage.COMPOSITE_REEVALUATION)


@dataclass(frozen=True, slots=True)
class AdasStageCompleteness:
    missing: tuple[AdasStage, ...]
    not_completed: tuple[AdasStage, ...]
    unfinished: tuple[AdasStage, ...]
    # Candidates evaluated without their own completed validation.
    candidate_gaps: tuple[tuple[str, AdasStage], ...]

    @property
    def complete(self) -> bool:
        return not (self.missing or self.not_completed or self.unfinished or self.candidate_gaps)


class AdasStageIncompleteError(RuntimeError):
    def __init__(self, report: AdasStageCompleteness) -> None:
        names = [stage.value for stage in (*report.missing, *report.not_completed, *report.unfinished)]
        names += [f"{stage.value}[{candidate_id}]" for candidate_id, stage in report.candidate_gaps]
        super().__init__("mandatory stages not performed: " + ", ".join(dict.fromkeys(names)))
        self.report = report


def check_stage_completeness(
    records: Sequence[AdasStageRecord],
    protocol: AdasStageProtocol,
    *,
    completed: Sequence[AdasStage] = W2_COMPLETED_STAGES,
    recorded: Sequence[AdasStage] = W2_RECORDED_STAGES,
) -> AdasStageCompleteness:
    """``records`` are those of one search run, read through a scoped store."""
    if len({(r.tenant_id, r.workspace_id, r.search_run_id) for r in records}) > 1:
        raise ValueError("records of more than one search run or scope")
    ended = [r for r in records if r.status is not AdasStageStatus.STARTED]
    ended_keys = {(r.stage, r.candidate_id, r.occurrence) for r in ended}
    missing: list[AdasStage] = []
    not_completed: list[AdasStage] = []
    for stage in (*completed, *recorded):
        of_stage = [r for r in records if r.stage == stage.value]
        if not of_stage:
            missing.append(stage)
        elif stage in completed and not any(_performed(r, stage, protocol) for r in of_stage):
            not_completed.append(stage)
    unfinished = tuple(
        dict.fromkeys(
            AdasStage(r.stage)
            for r in records
            if r.status is AdasStageStatus.STARTED and (r.stage, r.candidate_id, r.occurrence) not in ended_keys
        )
    )
    validated = {
        r.candidate_id
        for r in ended
        if r.stage == AdasStage.CANDIDATE_VALIDATION.value and r.status is AdasStageStatus.COMPLETED
    }
    gaps = tuple(
        (candidate_id, AdasStage.CANDIDATE_VALIDATION)
        for candidate_id in dict.fromkeys(
            r.candidate_id for r in records if r.stage == AdasStage.EVALUATION.value and r.candidate_id is not None
        )
        if candidate_id not in validated
    )
    return AdasStageCompleteness(tuple(missing), tuple(not_completed), unfinished, gaps)


def require_stage_completeness(records: Sequence[AdasStageRecord], protocol: AdasStageProtocol) -> None:
    report = check_stage_completeness(records, protocol)
    if not report.complete:
        raise AdasStageIncompleteError(report)


def _performed(record: AdasStageRecord, stage: AdasStage, protocol: AdasStageProtocol) -> bool:
    if record.status is AdasStageStatus.COMPLETED:
        return True
    return (
        stage is AdasStage.EXPERIENCE_RETRIEVAL
        and record.status is AdasStageStatus.DISABLED
        and not protocol.experience_retrieval_enabled
        and record.input_digest == protocol.digest()
    )
