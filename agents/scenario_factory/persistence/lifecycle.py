# © Artur Czarnecki. All rights reserved.

"""SFX-CON-14 lifecycle stream: append-only events, compare-and-swap pointer, digest chain."""

from __future__ import annotations

from typing import Protocol

from intergrax.contracts.decision_record import DecisionProposalRef

from agents.scenario_factory.contracts import ScenarioLifecycleRecord
from agents.scenario_factory.contracts.base import ArtifactVersionRef

from .approval_subject import ApprovalSubject
from .artifacts import SfxArtifactStore
from .errors import SfxConflict, SfxIntegrityError, SfxScopeViolation, SfxTransitionRejected
from .scope import LIFECYCLE_KIND, SfxScope, sfx_artifact_id

#: Gated lifecycle state -> kind of the human decision it needs.
_GATED = {"APPROVED": "BLUEPRINT_APPROVAL", "SANDBOX_CERTIFIED": "SANDBOX_CERTIFICATION"}
_BLUEPRINT_SCHEMA = "sfx.scenario_blueprint.v1"


class DecisionApprovalReader(Protocol):
    """Read side of the decision owner: did this person approve exactly this subject."""

    def is_approved(
        self,
        scope: SfxScope,
        proposal: DecisionProposalRef,
        *,
        subject: ApprovalSubject,
        approver_principal_id: str,
    ) -> bool: ...


class LifecycleStore:
    """The only writer of the lifecycle artifact. Without a reader, gated moves are refused."""

    def __init__(self, records: SfxArtifactStore, *, approvals: DecisionApprovalReader | None = None) -> None:
        self._records = records
        self._approvals = approvals

    def append(self, scope: SfxScope, record: ScenarioLifecycleRecord) -> None:
        scope.require(tenant_id=record.tenant_id, workspace_id=record.workspace_id)
        if record.artifact_id != sfx_artifact_id(record.scenario_id, LIFECYCLE_KIND):
            raise SfxScopeViolation("lifecycle records use the lifecycle artifact of their scenario")
        head = self.current(scope, record.scenario_id)
        if head is None:
            if record.sequence != 1 or record.previous_record_digest is not None:
                raise SfxConflict("the scenario has no lifecycle record to follow")
            if record.event_kind != "TRANSITION" or record.from_state is not None:
                raise SfxTransitionRejected("a lifecycle starts with the transition to DRAFT")
        else:
            if record.sequence != head.sequence + 1 or record.previous_record_digest != head.canonical_digest:
                raise SfxConflict("the lifecycle moved; re-read the current record")
            if record.from_state != head.to:
                raise SfxTransitionRejected(f"current state is {head.to}, not {record.from_state}")
        for ref in (record.subject_artifact_ref, record.engineering_job_ref):
            if ref is not None:
                self._records.require_reference(scope, record.scenario_id, ref)
        if record.event_kind == "TRANSITION" and record.to in _GATED and record.from_state != "BUILDING":
            self._require_approval(scope, record)
        self._records.append_envelope(scope, record)

    def current(self, scope: SfxScope, scenario_id: str) -> ScenarioLifecycleRecord | None:
        return self._records.current(scope, sfx_artifact_id(scenario_id, LIFECYCLE_KIND), ScenarioLifecycleRecord)

    def history(self, scope: SfxScope, scenario_id: str) -> tuple[ScenarioLifecycleRecord, ...]:
        """The verified chain; a missing, reordered or foreign record fails closed."""
        events = self._records.history(
            scope,
            sfx_artifact_id(scenario_id, LIFECYCLE_KIND),
            ScenarioLifecycleRecord,
        )
        previous: ScenarioLifecycleRecord | None = None
        for number, event in enumerate(events, start=1):
            expected_digest = None if previous is None else previous.canonical_digest
            expected_state = None if previous is None else previous.to
            if (
                event.scenario_id != scenario_id
                or event.sequence != number
                or event.previous_record_digest != expected_digest
                or event.from_state != expected_state
            ):
                raise SfxIntegrityError("lifecycle chain is broken")
            previous = event
        return events

    def _require_approval(self, scope: SfxScope, record: ScenarioLifecycleRecord) -> None:
        subject: ArtifactVersionRef | None = record.subject_artifact_ref
        binding_id = record.decision_binding_ref
        if subject is None or binding_id is None:
            raise SfxTransitionRejected("a gated transition names the approved version and its binding")
        if record.to == "APPROVED" and subject.schema_id != _BLUEPRINT_SCHEMA:
            raise SfxTransitionRejected("approval is of a blueprint version")
        binding = self._records.get_decision_binding(scope, binding_id)
        if binding is None or binding.work_item_id != record.work_item_id:
            raise SfxTransitionRejected("decision binding does not exist for the work item")
        approved = self._records.require_reference(scope, record.scenario_id, subject)
        bound = binding.work_artifact_version
        if (
            bound is None
            or bound.tenant_id != scope.tenant_id
            or bound.workspace_id != scope.workspace_id
            or bound.work_artifact_id != approved.work_artifact_id
            or bound.work_artifact_version_id != approved.work_artifact_version_id
        ):
            raise SfxTransitionRejected("the binding is not for the approved version")
        if self._approvals is None or not self._approvals.is_approved(
            scope,
            binding.decision_proposal,
            subject=ApprovalSubject(
                approval_kind=_GATED[record.to],
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=record.work_item_id,
                scenario_id=record.scenario_id,
                artifact_id=subject.artifact_id,
                version=subject.version,
                digest=subject.canonical_digest,
            ),
            approver_principal_id=binding.created_by_principal_id,
        ):
            raise SfxTransitionRejected("the bound decision is not known to be approved")
