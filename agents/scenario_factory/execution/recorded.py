# © Artur Czarnecki. All rights reserved.

"""The recorded sandbox run: one reserved, tenant-scoped SFX artifact per run id. No store of its own.

The record holds the sealed result and only the facts the runner can state: its own clock,
the measurement SHA of an injected trusted source and the median wall-clock time of the cases
that ran. Nothing meters tokens or cost, so those stay empty. Version 1 is the only version
that counts.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from statistics import median_low
from typing import ClassVar, Literal, Protocol

from pydantic import model_validator

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.contracts import (
    GitSha,
    PrincipalRef,
    RunMeasurements,
    SfxArtifactRecord,
    Timestamp,
)
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from agents.scenario_factory.persistence.scope import SANDBOX_RUN_KIND

from .errors import RunRecordRefused
from .models import SandboxRunResult

_UNMETERED = RunMeasurements(
    latency_p50_ms=None,
    latency_p95_ms=None,
    throughput_per_minute=None,
    tokens_total=None,
    cost_minor_units=None,
    currency=None,
)


def run_artifact_id(scenario_id: str, run_id: str) -> str:
    """One artifact per run; the run id is hashed because it may contain ':'."""
    return sfx_artifact_id(scenario_id, SANDBOX_RUN_KIND, canonical_digest(run_id).removeprefix("sha256:"))


class SandboxRunRecord(SfxArtifactRecord):
    """One finished run as the runner saw it."""

    SCHEMA_ID: ClassVar[str] = "sfx.sandbox_run_record.v1"

    schema_version: Literal["sfx.sandbox_run_record.v1"]
    run: SandboxRunResult
    started_at: Timestamp
    finished_at: Timestamp
    measurement_sha: GitSha
    measurements: RunMeasurements

    @model_validator(mode="after")
    def _is_the_record_of_its_run(self) -> SandboxRunRecord:
        run = self.run.verify_digest()
        if (run.tenant_id, run.workspace_id, run.scenario_id) != (
            self.tenant_id,
            self.workspace_id,
            self.scenario_id,
        ):
            raise ValueError("the record and its run are of different scopes")
        if self.artifact_id != run_artifact_id(run.scenario_id, run.run_id):
            raise ValueError("the artifact id does not name the run")
        if self.started_at > self.finished_at:
            raise ValueError("a run cannot finish before it starts")
        return self


class RunRecordCheck(Protocol):
    def require_recorded(self, scope: SfxScope, run: object) -> None:
        """Raise unless ``run`` equals the recorded run of its id."""
        ...


class RecordedSandboxRuns:
    """Read side over the SFX artifact store."""

    def __init__(self, records: SfxArtifactStore) -> None:
        self._records = records

    def get(self, scope: SfxScope, scenario_id: str, run_id: str) -> SandboxRunRecord | None:
        artifact_id = run_artifact_id(scenario_id, run_id)
        return self._records.get(scope, artifact_id, 1, SandboxRunRecord)

    def require_recorded(self, scope: SfxScope, run: object) -> None:
        if not isinstance(run, SandboxRunResult):
            raise RunRecordRefused("sfx.execution.run_unrecorded", "only a recorded sandbox run result is accepted")
        record = self.get(scope, run.scenario_id, run.run_id)
        if record is None:
            raise RunRecordRefused("sfx.execution.run_unrecorded", "no record of this run in the caller scope")
        if record.run != run:
            raise RunRecordRefused("sfx.execution.run_altered", "the run differs from the recorded one")


class MeasurementShaSource(Protocol):
    """Trusted statement of the source revision the runner measures."""

    def measurement_sha(self) -> str: ...


@dataclass(frozen=True, slots=True)
class RunStart:
    started_at: datetime
    measurement_sha: str


class SandboxRunRecorder:
    """The trusted write path of the run record; only the sandbox runner calls it."""

    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        clock: Callable[[], datetime],
        source: MeasurementShaSource,
        recorded_by: PrincipalRef,
    ) -> None:
        self._records = records
        self._clock = clock
        self._source = source
        self._recorded_by = recorded_by

    def start(self, scope: SfxScope, *, scenario_id: str, run_id: str, work_item_id: str) -> RunStart:
        """Refuse, before anything runs, a run that could not be recorded."""
        self._records.require_work_item(scope, work_item_id)
        if self._records.current_version_number(scope, run_artifact_id(scenario_id, run_id)):
            raise RunRecordRefused("sfx.execution.run_recorded", "this run id is already recorded")
        sha = self._source.measurement_sha()
        if re.fullmatch(r"[0-9a-f]{40}", sha) is None:
            raise RunRecordRefused("sfx.execution.measurement_sha", "the trusted source gave no commit SHA")
        return RunStart(self._clock(), sha)

    def record(
        self,
        scope: SfxScope,
        start: RunStart,
        run: SandboxRunResult,
        *,
        work_item_id: str,
        case_runtimes_ms: tuple[int, ...] = (),
    ) -> SandboxRunRecord:
        """``case_runtimes_ms`` holds the work time of each case that started work; empty is not measured."""
        measurements = _UNMETERED
        if case_runtimes_ms:
            # The median is always a measured value, never an average of two.
            measurements = RunMeasurements.model_validate(
                {**_UNMETERED.model_dump(), "latency_p50_ms": median_low(case_runtimes_ms)}
            )
        finished_at = self._clock()
        record = SandboxRunRecord.sealed(
            tenant_id=run.tenant_id,
            workspace_id=run.workspace_id,
            work_item_id=work_item_id,
            scenario_id=run.scenario_id,
            artifact_id=run_artifact_id(run.scenario_id, run.run_id),
            version=1,
            created_at=finished_at,
            created_by=self._recorded_by,
            run=run,
            started_at=start.started_at,
            finished_at=finished_at,
            measurement_sha=start.measurement_sha,
            measurements=measurements,
        )
        # Version 1 only: a second record of the run is a conflict, never an overwrite.
        self._records.append_envelope(scope, record)
        return record
