# © Artur Czarnecki. All rights reserved.

"""Schedule and stop a deployed diagnostic scenario (SFP-S8-09).

The starts are the ones of SFP-S11-02 on the platform recurrence rule and task queue; the stop is the
kill switch of SFP-S11-05. This module only states which approved version they may start.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from pydantic import ValidationError

from ..blueprint.errors import ApprovalError
from ..catalog.loading import load_ref
from ..contracts import (
    ArtifactVersionRef,
    PrincipalRef,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioQualificationRecord,
)
from ..contracts.base import SfxArtifactRecord
from ..contracts.records import ApprovalKind
from ..deployment import DeploymentRecord, DeploymentRefused, IncidentRecord, IncidentService
from ..deployment.service import read_deployment
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.errors import SfxPersistenceError
from ..persistence.scope import DIAGNOSIS_SCHEDULE_KIND, SfxScope, sfx_artifact_id
from .contracts import DiagnosisLimits, DiagnosisSchedule


class QualificationApprovalCheck(Protocol):
    """Satisfied by ``ScenarioApprovalService``."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None: ...


@dataclass(frozen=True)
class ScheduleOrder:
    scenario_id: str
    deployment_id: str
    qualification_ref: ArtifactVersionRef
    blueprint_ref: ArtifactVersionRef
    approval: ScenarioApprovalRef
    limits: DiagnosisLimits


def _refused(code: str, message: str) -> DeploymentRefused:
    return DeploymentRefused(f"sfx.diagnosis.{code}", message)


class DiagnosisScheduleService:
    def __init__(
        self, *, records: SfxArtifactStore, approvals: QualificationApprovalCheck, incidents: IncidentService
    ) -> None:
        self._records = records
        self._approvals = approvals
        self._incidents = incidents

    def schedule(
        self, scope: SfxScope, order: ScheduleOrder, *, scheduled_by: PrincipalRef, at: datetime
    ) -> DiagnosisSchedule:
        """A person schedules the deployed version; the approval must cover its qualification."""
        if scheduled_by.actor_kind != "HUMAN":
            raise _refused("not_a_person", "only a person schedules a diagnosis")
        deployment = read_deployment(self._records, scope, order.scenario_id, order.deployment_id)
        if deployment.start.schedule is None and not deployment.start.event_types:
            raise _refused(
                "no_trigger",
                f"deployment {order.deployment_id} names no schedule and no event type; deploy it with one",
            )
        artifact_id = sfx_artifact_id(order.scenario_id, DIAGNOSIS_SCHEDULE_KIND, order.deployment_id)
        number = self._records.current_version_number(scope, artifact_id)
        try:
            record = DiagnosisSchedule.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=deployment.work_item_id,
                scenario_id=order.scenario_id,
                artifact_id=artifact_id,
                version=number + 1,
                created_at=at.isoformat(),
                created_by=scheduled_by,
                deployment_id=order.deployment_id,
                package=deployment.package,
                qualification_ref=order.qualification_ref,
                blueprint_ref=order.blueprint_ref,
                approval=order.approval,
                limits=order.limits,
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"]) or "record"
            raise _refused("invalid", f"{where}: {first['msg']}") from error
        self.require_approved(scope, record, deployment)
        current = self.current(scope, order.scenario_id, order.deployment_id)
        stamp = {"version", "created_at", "canonical_digest"}
        if current is not None and current.model_dump(exclude=stamp) == record.model_dump(exclude=stamp):
            return current
        self._records.append_envelope(scope, record)
        return record

    def current(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> DiagnosisSchedule | None:
        artifact_id = sfx_artifact_id(scenario_id, DIAGNOSIS_SCHEDULE_KIND, deployment_id)
        return self._records.current(scope, artifact_id, DiagnosisSchedule)

    def require_approved(self, scope: SfxScope, schedule: DiagnosisSchedule, deployment: DeploymentRecord) -> None:
        """The deployed version is the qualified, approved, diagnostic one; anything unknown refuses."""
        if deployment.package != schedule.package:
            raise _refused(
                "version_changed",
                f"{deployment.deployment_id} now runs {deployment.package.package_version}, the schedule was "
                f"approved for {schedule.package.package_version}; qualify, approve and schedule the new version",
            )
        try:
            qualification = load_ref(
                self._records, scope, schedule.scenario_id, schedule.qualification_ref, ScenarioQualificationRecord
            )
            latest = self._records.current(scope, qualification.artifact_id, ScenarioQualificationRecord)
            blueprint = load_ref(self._records, scope, schedule.scenario_id, schedule.blueprint_ref, ScenarioBlueprint)
        except SfxPersistenceError as error:
            raise _refused("evidence_unknown", f"{error}; name the stored qualification and blueprint") from error
        if latest != qualification or qualification.verdict != "PASS":
            raise _refused("not_qualified", "the qualification is not the current passing one; qualify the version")
        if qualification.package != schedule.package:
            raise _refused(
                "version_not_qualified",
                f"the qualification covers {qualification.package.package_version}, not the deployed version",
            )
        if blueprint.canonical_digest != qualification.blueprint_digest:
            raise _refused("blueprint_mismatch", "the blueprint is not the one that was qualified")
        if blueprint.scenario_type != "diagnostic":
            raise _refused(
                "not_diagnostic",
                f"the blueprint is of type {blueprint.scenario_type or 'not stated'}; only diagnostic is scheduled",
            )
        try:
            self._approvals.require_valid(
                schedule.approval,
                qualification,
                approval_kind="SANDBOX_CERTIFICATION",
                contributors=(qualification.implementer,),
            )
        except ApprovalError as error:
            raise _refused("approval_invalid", f"{error.code}: {error}; approve this version") from error

    def stop(
        self,
        scope: SfxScope,
        scenario_id: str,
        deployment_id: str,
        *,
        stopped_by: PrincipalRef,
        accepted_dependents: tuple[str, ...] = (),
    ) -> IncidentRecord:
        """No further start by any trigger until a person resumes the deployment (SFP-S11-05)."""
        if stopped_by.actor_kind != "HUMAN":
            raise _refused("not_a_person", "only a person stops a diagnosis here")
        return self._incidents.suspend(
            scope,
            scenario_id,
            deployment_id,
            cause_code="diagnosis-stopped",
            suspended_by=stopped_by,
            accepted_dependents=accepted_dependents,
        )
