# © Artur Czarnecki. All rights reserved.

"""SFP-S15-03: freeze the expectations, then open, close and judge generating runs.

The principals and the clock are given by the composing host, never read from a record of a run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from typing import Final

from intergrax.contracts.validation import compute_sha256_content_digest
from pydantic import ValidationError

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import PrincipalRef
from agents.scenario_factory.evaluation.contracts import CriterionVerdict
from agents.scenario_factory.persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import REGENERATION_COMPARISON_KIND
from agents.scenario_factory.takeover.scenario_list import ScenarioList

from .comparison import find_run
from .errors import RegenerationRefusalCode, RegenerationRefused
from .records import (
    BASE_MEASURES,
    COST,
    INTERVENTIONS,
    TIME,
    FrozenCriterion,
    FrozenData,
    FrozenExpectations,
    FrozenMeasure,
    GenerationRun,
    Measurement,
    RefusedRead,
    RegenerationComparisonRecord,
)

#: Other writers of the same record that a refused read waits out before it gives up.
_WRITE_ATTEMPTS: Final = 5


@dataclass(frozen=True, slots=True)
class FreezeRequest:
    scenario_id: str
    work_item_id: str
    scenario_path: str
    criteria: Sequence[FrozenCriterion]
    #: Synthetic data of the scenario; only its digests are kept.
    data: Mapping[str, bytes]
    measures: Sequence[FrozenMeasure]
    hand_built: Sequence[Measurement]
    hand_built_by: Sequence[str]
    #: Places of the hand-built version besides the folder on the list (for example its tests).
    further_hidden_paths: Sequence[str] = ()


class RegenerationComparisons:
    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def record(self, scope: SfxScope, scenario_id: str) -> RegenerationComparisonRecord:
        found = self._records.current(scope, _artifact_id(scenario_id), RegenerationComparisonRecord)
        if found is None:
            raise RegenerationRefused(
                RegenerationRefusalCode.NOT_FROZEN,
                f"{scenario_id}: no frozen expectations; an independent author freezes them first",
            )
        return found

    def read_by(self, scope: SfxScope, scenario_id: str, reader: PrincipalRef) -> RegenerationComparisonRecord:
        """The record for a person; whoever generates the scenario never sees the expectations."""
        record = self.record(scope, scenario_id)
        if any(run.generator.principal_id == reader.principal_id for run in record.runs):
            raise RegenerationRefused(
                RegenerationRefusalCode.AUTHOR_NOT_INDEPENDENT,
                f"{scenario_id}: you generated this scenario; the expectations stay hidden from you",
            )
        return record

    def freeze(
        self, scope: SfxScope, request: FreezeRequest, *, listed: ScenarioList, author: PrincipalRef, at: datetime
    ) -> RegenerationComparisonRecord:
        """Write the expectations; they may be replaced until the first generating run starts."""
        row = next((item for item in listed.rows if item.path == request.scenario_path), None)
        if row is None or row.disposition == "LEFT_OUT":
            raise RegenerationRefused(
                RegenerationRefusalCode.NOT_ON_LIST,
                f"{request.scenario_path}: not a scenario of the scenario list; use the path of an included row",
            )
        if author.principal_id in request.hand_built_by:
            raise RegenerationRefused(
                RegenerationRefusalCode.AUTHOR_NOT_INDEPENDENT,
                f"{author.principal_id} built the scenario; another party writes its criteria",
            )
        for path in request.further_hidden_paths:
            _require_relative(path)
        previous = self._records.current(scope, _artifact_id(request.scenario_id), RegenerationComparisonRecord)
        if previous is not None and (previous.runs or previous.frozen.scenario_path != request.scenario_path):
            raise RegenerationRefused(
                RegenerationRefusalCode.ALREADY_FROZEN,
                f"{request.scenario_id}: a run used these expectations, or they belong to another scenario",
            )
        try:
            frozen = FrozenExpectations.model_validate(
                {
                    "scenario_name": request.scenario_path.rsplit("/", 1)[-1],
                    "scenario_path": request.scenario_path,
                    "criteria": tuple(request.criteria),
                    "data": tuple(
                        FrozenData(data_id=key, content_digest=compute_sha256_content_digest(value))
                        for key, value in request.data.items()
                    ),
                    "measures": tuple(request.measures),
                    "hidden_paths": tuple({request.scenario_path, *request.further_hidden_paths}),
                    "hand_built": tuple(request.hand_built),
                    "hand_built_by": tuple(request.hand_built_by),
                    "authored_by": author,
                    "frozen_at": at,
                }
            )
        except ValidationError as exc:
            reasons = "; ".join(f"{error['loc']}: {error['msg']}" for error in exc.errors())
            raise RegenerationRefused(RegenerationRefusalCode.INVALID_CRITERIA, f"correct {reasons}") from exc
        record = RegenerationComparisonRecord.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=request.work_item_id,
            scenario_id=request.scenario_id,
            artifact_id=_artifact_id(request.scenario_id),
            version=1 if previous is None else previous.version + 1,
            created_at=at,
            created_by=author,
            frozen=frozen,
            criteria_digest=canonical_digest(frozen),
            runs=(),
        )
        self._records.append_envelope(scope, record)
        return record

    def start_run(
        self,
        scope: SfxScope,
        scenario_id: str,
        *,
        run_id: str,
        criteria_digest: str,
        generator: PrincipalRef,
        at: datetime,
    ) -> RegenerationComparisonRecord:
        record = self.record(scope, scenario_id)
        if criteria_digest != record.criteria_digest:
            raise RegenerationRefused(
                RegenerationRefusalCode.CRITERIA_CHANGED,
                f"{scenario_id}: the run names other criteria than the frozen ones; read the record and retry",
            )
        if generator.principal_id == record.frozen.authored_by.principal_id:
            raise RegenerationRefused(
                RegenerationRefusalCode.AUTHOR_NOT_INDEPENDENT,
                f"{generator.principal_id} wrote the criteria; another party generates the scenario",
            )
        if any(run.run_id == run_id for run in record.runs):
            raise RegenerationRefused(RegenerationRefusalCode.RUN_STATE, f"run {run_id!r} was already started")
        run = GenerationRun.model_validate(
            {"run_id": run_id, "generator": generator, "criteria_digest": criteria_digest, "started_at": at}
        )
        return self._publish(scope, record, (*record.runs, run), generator, at)

    def finish_run(
        self,
        scope: SfxScope,
        scenario_id: str,
        *,
        run_id: str,
        data: Mapping[str, bytes],
        cost: Measurement,
        interventions: Measurement,
        measures: Sequence[Measurement],
        at: datetime,
    ) -> RegenerationComparisonRecord:
        """Close the run. Time is taken from its start and end; the rest is stated, recorded or not."""
        record = self.record(scope, scenario_id)
        run = find_run(record, run_id)
        if run.finished_at is not None:
            raise RegenerationRefused(RegenerationRefusalCode.RUN_STATE, f"run {run_id!r} is already finished")
        used = {key: compute_sha256_content_digest(value) for key, value in data.items()}
        if used != {item.data_id: item.content_digest for item in record.frozen.data}:
            raise RegenerationRefused(
                RegenerationRefusalCode.DATA_CHANGED,
                f"run {run_id!r}: the data is not the frozen data; run it again with exactly the frozen data",
            )
        declared = {item.measure_id: item.unit for item in record.frozen.measures}
        stated = {item.measure_id: item for item in measures}
        wrong_unit = any(item.unit not in (None, declared.get(key)) for key, item in stated.items())
        if (cost.measure_id, interventions.measure_id) != (COST, INTERVENTIONS) or wrong_unit:
            raise _incomplete(run_id, "cost and interventions under their ids and declared measures in their units")
        if len(stated) != len(measures) or stated.keys() != declared.keys() or BASE_MEASURES & stated.keys():
            raise _incomplete(run_id, f"exactly the declared measures {sorted(declared)}, recorded or not")
        try:
            finished = GenerationRun.model_validate({**dict(run), "finished_at": at})
        except ValidationError as exc:
            raise RegenerationRefused(RegenerationRefusalCode.RUN_STATE, f"run {run_id!r}: give a valid end") from exc
        started = datetime.fromisoformat(run.started_at)
        ended = datetime.fromisoformat(finished.finished_at or run.started_at)
        if ended < started:
            raise RegenerationRefused(RegenerationRefusalCode.RUN_STATE, f"run {run_id!r} ends before it started")
        time = Measurement.recorded(TIME, int((ended - started).total_seconds()), "s", f"run:{run_id}")
        closed = GenerationRun.model_validate({**dict(finished), "measures": (time, cost, interventions, *measures)})
        return self._publish(scope, record, _replaced(record, closed), run.generator, at)

    def judge_run(
        self,
        scope: SfxScope,
        scenario_id: str,
        *,
        run_id: str,
        results: Sequence[CriterionVerdict],
        judge: PrincipalRef,
        at: datetime,
    ) -> RegenerationComparisonRecord:
        """A frozen criterion without a result is ``INSUFFICIENT_EVIDENCE``, never a pass."""
        record = self.record(scope, scenario_id)
        run = find_run(record, run_id)
        if run.finished_at is None or run.judged_by is not None:
            raise RegenerationRefused(RegenerationRefusalCode.RUN_STATE, f"run {run_id!r}: judge a finished run once")
        if judge.principal_id == run.generator.principal_id:
            raise RegenerationRefused(
                RegenerationRefusalCode.JUDGE_NOT_INDEPENDENT, f"{judge.principal_id} generated run {run_id!r}"
            )
        given = {item.criterion_id: item for item in results}
        criteria = {item.criterion_id for item in record.frozen.criteria}
        if len(given) != len(results) or given.keys() - criteria:
            raise RegenerationRefused(
                RegenerationRefusalCode.INVALID_CRITERIA, "give each frozen criterion at most one result"
            )
        unproven = sorted(key for key, item in given.items() if item.result == "PASS" and not item.evidence_refs)
        if unproven:
            raise RegenerationRefused(
                RegenerationRefusalCode.NO_EVIDENCE, f"name the evidence of the passing criteria {unproven}"
            )
        complete = tuple(
            given.get(key, CriterionVerdict(criterion_id=key, result="INSUFFICIENT_EVIDENCE"))
            for key in sorted(criteria)
        )
        judged = GenerationRun.model_validate({**dict(run), "judged_by": judge, "results": complete})
        return self._publish(scope, record, _replaced(record, judged), judge, at)

    def record_refused_read(
        self,
        scope: SfxScope,
        scenario_id: str,
        *,
        run_id: str,
        path: str,
        reason: str,
        clock: Callable[[], datetime],
    ) -> None:
        """Add one attempt to the run; another writer in between is waited out."""
        for attempt in range(_WRITE_ATTEMPTS):
            record = self.record(scope, scenario_id)
            run = find_run(record, run_id)
            at = clock()
            name = path[:1000] or "(empty)"
            earlier = next((item for item in run.refused_reads if item.path == name), None)
            entry = RefusedRead.model_validate(
                {
                    "path": name,
                    "reason": reason if earlier is None else earlier.reason,
                    "first_at": at if earlier is None else earlier.first_at,
                    "attempts": 1 if earlier is None else earlier.attempts + 1,
                }
            )
            reads = (*(item for item in run.refused_reads if item.path != name), entry)
            changed = GenerationRun.model_validate({**dict(run), "refused_reads": reads})
            try:
                self._publish(scope, record, _replaced(record, changed), run.generator, at)
            except SfxConflict:
                if attempt == _WRITE_ATTEMPTS - 1:
                    raise
            else:
                return

    def _publish(
        self,
        scope: SfxScope,
        record: RegenerationComparisonRecord,
        runs: tuple[GenerationRun, ...],
        actor: PrincipalRef,
        at: datetime,
    ) -> RegenerationComparisonRecord:
        fields = dict(record)
        del fields["canonical_digest"]
        fields.update(version=record.version + 1, created_at=at, created_by=actor, runs=runs)
        updated = RegenerationComparisonRecord.sealed(**fields)
        self._records.append_envelope(scope, updated)
        return updated


def _artifact_id(scenario_id: str) -> str:
    return sfx_artifact_id(scenario_id, REGENERATION_COMPARISON_KIND)


def _replaced(record: RegenerationComparisonRecord, run: GenerationRun) -> tuple[GenerationRun, ...]:
    return tuple(run if item.run_id == run.run_id else item for item in record.runs)


def _incomplete(run_id: str, what: str) -> RegenerationRefused:
    return RegenerationRefused(RegenerationRefusalCode.MEASURES_INCOMPLETE, f"run {run_id!r}: state {what}")


def _require_relative(path: str) -> None:
    parts = PurePosixPath(path).parts
    if not parts or path.startswith("/") or "\\" in path or ":" in path or ".." in parts or "." in parts:
        raise RegenerationRefused(
            RegenerationRefusalCode.INVALID_CRITERIA, f"{path!r}: give a repository path with forward slashes"
        )
