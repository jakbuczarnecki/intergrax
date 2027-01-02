# © Artur Czarnecki. All rights reserved.

"""The diagnosis repeated after a measured effect, over the existing schedule, worker and portfolio."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol

from ..canonical import canonical_digest
from ..contracts import PrincipalRef, ScenarioValueReport
from ..contracts.base import ArtifactVersionRef, SfxArtifactRecord
from ..deployment import RunRef
from ..deployment.journal import WorkJournal
from ..deployment.starter import StartOutcome
from ..discovery.finding_check import run_sources
from ..discovery.finding_service import DiagnosticFindingService
from ..execution.recorded import RecordedSandboxRuns, SandboxRunRecord
from ..persistence import SfxArtifactStore, SfxConflict, SfxScope, sfx_artifact_id
from ..persistence.scope import DIAGNOSIS_DELTA_KIND, OPPORTUNITY_SIGHTING_KIND, REDIAGNOSIS_REQUEST_KIND
from ..portfolio.contracts import OpportunitySighting
from ..portfolio.service import NOT_A_VALUE_CLAIM
from ..testplan import CaseInputSource
from .comparison import ReceivedData, compare_losses
from .contracts import ComparedRun, DiagnosisDelta, RediagnosisRequest, RulePack
from .errors import refused

#: The event type a deployment of a diagnosis names to allow the repeated run.
EFFECT_EVENT: Final = "effect.measured"


class EventStarter(Protocol):
    """``DeploymentStarter`` of the scheduled diagnosis: one job per event, whatever is delivered twice."""

    def event(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, *, event_type: str, event_id: str
    ) -> StartOutcome: ...


@dataclass(frozen=True, slots=True)
class Rediagnosis:
    records: SfxArtifactStore
    starter: EventStarter
    journal: WorkJournal
    findings: DiagnosticFindingService
    inputs: CaseInputSource
    clock: Callable[[], datetime]

    def request(
        self,
        scope: SfxScope,
        *,
        effect_ref: ArtifactVersionRef,
        effect_scenario_id: str,
        diagnosis_scenario_id: str,
        deployment_id: str,
        requested_by: PrincipalRef,
    ) -> RediagnosisRequest:
        """Ask for one run for this measured effect; asking again returns the same request.

        A run refused for lack of newer data is the exception: asking again then starts a further
        attempt. Every attempt and every refusal stays in the history of the request.
        """
        effect = self._effect(scope, effect_ref, effect_scenario_id)
        artifact_id = _id(diagnosis_scenario_id, REDIAGNOSIS_REQUEST_KIND, effect.canonical_digest)
        stored = self.records.current(scope, artifact_id, RediagnosisRequest)
        if stored is not None and stored.refused_run_id is None:
            return stored
        attempt = 1 if stored is None else stored.attempt + 1
        event_id = effect.canonical_digest.removeprefix("sha256:")
        measured_at = datetime.fromisoformat(effect.created_at)
        earlier = [
            item
            for item in self._sightings(scope, diagnosis_scenario_id)
            if datetime.fromisoformat(item.observed_at) < measured_at
        ]
        if not earlier:
            raise refused(
                "no_earlier_run",
                f"{diagnosis_scenario_id} has no diagnosis from before the effect; there is nothing to compare with",
            )
        baseline = max(earlier, key=lambda item: (datetime.fromisoformat(item.observed_at), item.artifact_id))
        outcome = self.starter.event(
            scope,
            diagnosis_scenario_id,
            deployment_id,
            event_type=EFFECT_EVENT,
            event_id=event_id if attempt == 1 else f"{event_id}-{attempt}",
        )
        if outcome.status == "LATE":
            raise refused("start_missed", f"the start of {deployment_id} was recorded as missed; ask the operator")
        record = RediagnosisRequest.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=baseline.work_item_id,
            scenario_id=diagnosis_scenario_id,
            artifact_id=artifact_id,
            version=1 if stored is None else stored.version + 1,
            created_at=self.clock().isoformat(),
            created_by=requested_by,
            effect_ref=effect_ref,
            effect_scenario_id=effect_scenario_id,
            deployment_id=deployment_id,
            start_key=outcome.key,
            earlier_run_id=baseline.run_id,
            attempt=attempt,
            refused_run_id=None,
            refused_reason=None,
        )
        try:
            self.records.append_envelope(scope, record)
        except SfxConflict:
            # Of two requests at once the first record wins; both asked for the same start.
            return self._written(scope, artifact_id, RediagnosisRequest)
        return record

    def compare(
        self, scope: SfxScope, *, effect_ref: ArtifactVersionRef, diagnosis_scenario_id: str, compared_by: PrincipalRef
    ) -> DiagnosisDelta:
        """The stored result of the repeated run against the earlier one; computed once."""
        artifact_id = _id(diagnosis_scenario_id, DIAGNOSIS_DELTA_KIND, effect_ref.canonical_digest)
        stored = self.records.current(scope, artifact_id, DiagnosisDelta)
        if stored is not None:
            return stored
        request_id = _id(diagnosis_scenario_id, REDIAGNOSIS_REQUEST_KIND, effect_ref.canonical_digest)
        request = self.records.current(scope, request_id, RediagnosisRequest)
        if request is None:
            raise refused("not_requested", "no repeated diagnosis was asked for this effect; request it first")
        later_run_id = self._finished_run(scope, request)
        earlier, earlier_run = self._side(scope, diagnosis_scenario_id, request.earlier_run_id)
        later, later_run = self._side(scope, diagnosis_scenario_id, later_run_id)
        before, after = run_sources(earlier_run.run), run_sources(later_run.run)
        if set(after.values()) <= set(before.values()) or datetime.fromisoformat(
            later.observed_at
        ) <= datetime.fromisoformat(earlier.observed_at):
            reason = (
                f"run {later_run_id} did not receive newer data than run {earlier.run_id}; "
                "deliver the newer export and request again"
            )
            self._refuse(scope, request, later_run_id, reason, compared_by)
            raise refused("no_newer_data", reason)
        earlier_side, later_side = _compared(earlier, earlier_run), _compared(later, later_run)
        same_rules = earlier_side.rules == later_side.rules
        items = compare_losses(
            earlier,
            later,
            same_rules=same_rules,
            earlier_data=ReceivedData(self.inputs, earlier_run.run),
            later_data=ReceivedData(self.inputs, later_run.run),
            findings=[
                finding
                for run_id in (earlier.run_id, later.run_id)
                for finding in self.findings.findings(scope, scenario_id=diagnosis_scenario_id, run_id=run_id)
            ],
        )
        record = DiagnosisDelta.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=request.work_item_id,
            scenario_id=diagnosis_scenario_id,
            artifact_id=artifact_id,
            version=1,
            created_at=self.clock().isoformat(),
            created_by=compared_by,
            effect_ref=effect_ref,
            request_ref=request.artifact_ref(),
            earlier=earlier_side,
            later=later_side,
            same_rules=same_rules,
            items=items,
            nothing_new=not any(item.status in ("NEW", "CHANGED") for item in items),
            statement=NOT_A_VALUE_CLAIM,
        )
        try:
            self.records.append_envelope(scope, record)
        except SfxConflict:
            return self._written(scope, artifact_id, DiagnosisDelta)
        return record

    def _refuse(self, scope: SfxScope, request: RediagnosisRequest, run_id: str, reason: str, by: PrincipalRef) -> None:
        """Record the refused attempt once; it is what allows a further attempt."""
        if request.refused_run_id is not None:
            return
        values = dict(request)
        values.update(
            version=request.version + 1,
            created_at=self.clock().isoformat(),
            created_by=by,
            refused_run_id=run_id,
            refused_reason=reason,
        )
        values.pop("canonical_digest")
        # A conflict means another call recorded the same refusal first.
        with suppress(SfxConflict):
            self.records.append_envelope(scope, RediagnosisRequest.sealed(**values))

    def _written[T: SfxArtifactRecord](self, scope: SfxScope, artifact_id: str, record_type: type[T]) -> T:
        found = self.records.current(scope, artifact_id, record_type)
        assert found is not None  # a conflict means a version is stored
        return found

    def _effect(self, scope: SfxScope, ref: ArtifactVersionRef, scenario_id: str) -> ScenarioValueReport:
        found = None
        if ref.schema_id == ScenarioValueReport.SCHEMA_ID and ref.artifact_id.startswith(f"sfx:{scenario_id}:"):
            found = self.records.get(scope, ref.artifact_id, ref.version, ScenarioValueReport)
        if found is None or found.canonical_digest != ref.canonical_digest:
            raise refused("effect_unknown", f"{scenario_id} has no such value record; name a stored one")
        if found.basis != "MEASURED":
            raise refused("effect_not_measured", "the value record is an estimate; measure the effect first")
        return found

    def _sightings(self, scope: SfxScope, scenario_id: str) -> list[OpportunitySighting]:
        prefix = sfx_artifact_id(scenario_id, OPPORTUNITY_SIGHTING_KIND, "x").removesuffix("x")
        found = [
            self.records.current(scope, artifact_id, OpportunitySighting)
            for artifact_id in self.records.workspace_artifact_ids(scope)
            if artifact_id.startswith(prefix)
        ]
        return [item for item in found if item is not None]

    def _finished_run(self, scope: SfxScope, request: RediagnosisRequest) -> str:
        row = self.journal.run_row(RunRef(scope, request.scenario_id, request.deployment_id, request.start_key))
        if row is None or row["state"] != "DONE" or row.get("admission") != "ADMITTED" or row.get("run_id") is None:
            state = "not started" if row is None else f"{row['state']}, admission {row.get('admission')}"
            raise refused("run_not_finished", f"the repeated diagnosis is {state}; run the worker or see the run row")
        return str(row["run_id"])

    def _side(self, scope: SfxScope, scenario_id: str, run_id: str) -> tuple[OpportunitySighting, SandboxRunRecord]:
        artifact_id = _id(scenario_id, OPPORTUNITY_SIGHTING_KIND, canonical_digest(run_id))
        sighting = self.records.current(scope, artifact_id, OpportunitySighting)
        run = RecordedSandboxRuns(self.records).get(scope, scenario_id, run_id)
        if sighting is None or run is None or run.run.canonical_digest != sighting.run_digest:
            raise refused("run_missing", f"run {run_id} has no matching record and sighting; take the run in again")
        return sighting, run


def attempts(
    records: SfxArtifactStore, scope: SfxScope, *, effect_ref: ArtifactVersionRef, diagnosis_scenario_id: str
) -> list[RediagnosisRequest]:
    """The history of the request of one effect, oldest first: every attempt and every refusal."""
    artifact_id = _id(diagnosis_scenario_id, REDIAGNOSIS_REQUEST_KIND, effect_ref.canonical_digest)
    if records.current(scope, artifact_id, RediagnosisRequest) is None:
        raise refused("not_requested", "no repeated diagnosis was asked for this effect; request it first")
    return sorted(records.history(scope, artifact_id, RediagnosisRequest), key=lambda item: item.version)


def stored_comparison(
    records: SfxArtifactStore, scope: SfxScope, *, effect_ref: ArtifactVersionRef, diagnosis_scenario_id: str
) -> DiagnosisDelta | None:
    artifact_id = _id(diagnosis_scenario_id, DIAGNOSIS_DELTA_KIND, effect_ref.canonical_digest)
    return records.current(scope, artifact_id, DiagnosisDelta)


def _id(scenario_id: str, kind: str, digest: str) -> str:
    return sfx_artifact_id(scenario_id, kind, digest.removeprefix("sha256:"))


def _compared(sighting: OpportunitySighting, record: SandboxRunRecord) -> ComparedRun:
    return ComparedRun(
        run_id=sighting.run_id,
        run_digest=sighting.run_digest,
        observed_at=sighting.observed_at,
        rules=RulePack(
            package_tree_digest=record.run.package_tree_digest, blueprint_digest=record.run.blueprint_digest
        ),
        hypotheses_not_compared=sighting.hypotheses,
    )
