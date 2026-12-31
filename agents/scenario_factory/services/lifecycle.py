# © Artur Czarnecki. All rights reserved.

"""The lifecycle follows the facts the product operations produce.

``LifecycleStore`` is the only writer; this module only builds the next record from the current head.
Each step is taken once: an operation that is repeated after an interruption appends what is missing
and nothing that is already recorded.

A scenario that has a problem statement must have a lifecycle record. A scenario that was never opened
through ``sfx.open_scenario`` or a clone has neither: nothing is recorded for it, and no gated state is
reachable for it.
"""

from __future__ import annotations

from typing import Final, Literal

from ..catalog.reuse import PROBLEM_KIND
from ..contracts import (
    ArtifactVersionRef,
    Door,
    EngineeringHandoffRequest,
    EngineeringJobRecord,
    LifecycleState,
    PrincipalRef,
    ScenarioLifecycleRecord,
)
from ..persistence import (
    LifecycleStore,
    SfxArtifactStore,
    SfxIntegrityError,
    SfxScope,
    SfxTransitionRejected,
    sfx_artifact_id,
)
from .ports import SfxPorts, bound

Intervention = Literal["DESIGNED_ANSWER", "DESIGNED_APPROVAL", "MANUAL_EDIT", "AUTOMATED"]

#: Informational projection of ADR-SFX-002 D7.
_PROJECTION: Final = {
    "DRAFT": "DESIGN",
    "DISCOVERED": "DESIGN",
    "SPECIFIED": "DESIGN",
    "BLUEPRINTED": "DESIGN",
    "APPROVED": "ACCEPTED_FOR_IMPLEMENTATION",
    "BUILDING": "ACCEPTED_FOR_IMPLEMENTATION",
    "BUILT": "IMPLEMENTATION_INITIALIZED",
    "SANDBOX_TESTED": "EXECUTABLE",
    "SANDBOX_CERTIFIED": "VERIFIED",
    "ADMISSION_DOSSIER_READY": "VERIFIED",
}


class ScenarioProgress:
    """The lifecycle of one scenario as seen by one authenticated operation."""

    def __init__(
        self,
        ports: SfxPorts,
        scope: SfxScope,
        scenario_id: str,
        actor: PrincipalRef,
        door: Door | None = None,
    ) -> None:
        self._ports = ports
        self._records: SfxArtifactStore = bound(ports.records, "records")
        self._store = LifecycleStore(self._records, approvals=ports.decision_approvals)
        self._scope = scope
        self._scenario_id = scenario_id
        self._actor = actor
        self._door = door

    def head(self) -> ScenarioLifecycleRecord | None:
        head = self._store.current(self._scope, self._scenario_id)
        if head is None and self._records.current_version_number(
            self._scope, sfx_artifact_id(self._scenario_id, PROBLEM_KIND)
        ):
            raise SfxTransitionRejected(
                "the scenario has no lifecycle record; repeat sfx.open_scenario or sfx.scenario_clone"
            )
        return head

    def require(self, *states: LifecycleState) -> ScenarioLifecycleRecord | None:
        """The head, refused before any write when the operation does not fit its state."""
        head = self.head()
        if head is not None and head.to not in states:
            raise SfxTransitionRejected(f"the operation needs {' or '.join(states)}; the scenario is {head.to}")
        return head

    def names(self, subject: ArtifactVersionRef) -> bool:
        """True when the history already records this exact version, so a repeated request adds nothing."""
        return any(
            event.subject_artifact_ref == subject for event in self._store.history(self._scope, self._scenario_id)
        )

    def require_submittable(self, request_ref: ArtifactVersionRef) -> ScenarioLifecycleRecord | None:
        """A new submission needs APPROVED; a repeated one is recognised by its request."""
        head = self.head()
        if head is None or head.to == "APPROVED":
            return head
        if any(
            event.to == "BUILDING" and event.subject_artifact_ref == request_ref
            for event in self._store.history(self._scope, self._scenario_id)
        ):
            return head
        raise SfxTransitionRejected(f"an engineering submission needs APPROVED; the scenario is {head.to}")

    def advance(
        self,
        head: ScenarioLifecycleRecord,
        to: LifecycleState,
        *,
        subject: ArtifactVersionRef,
        reason: str,
        evidence: tuple[str, ...] = (),
        intervention: Intervention = "AUTOMATED",
        binding: str | None = None,
        job: ArtifactVersionRef | None = None,
    ) -> ScenarioLifecycleRecord:
        return self._append(
            head,
            event_kind="TRANSITION",
            to=to,
            subject=subject,
            reason=reason,
            evidence=evidence or (subject.canonical_digest,),
            intervention=intervention,
            binding=binding,
            job=job,
        )

    def revise(
        self,
        head: ScenarioLifecycleRecord,
        *,
        subject: ArtifactVersionRef,
        reason: str,
        intervention: Intervention = "MANUAL_EDIT",
        binding: str | None = None,
    ) -> None:
        """A new artifact version without a state change."""
        if head.subject_artifact_ref == subject:
            return
        self._append(
            head,
            event_kind="ARTIFACT_REVISION",
            to=head.to,
            subject=subject,
            reason=reason,
            evidence=(subject.canonical_digest,),
            intervention=intervention,
            binding=binding,
            job=head.engineering_job_ref,
        )

    def follow_job(self, job: EngineeringJobRecord) -> None:
        """Record what the job says: its acceptance, then its delivery or its failure."""
        head = self.head()
        if head is None:
            return
        recorded = any(
            event.engineering_job_ref is not None and event.engineering_job_ref.artifact_id == job.artifact_id
            for event in self._store.history(self._scope, self._scenario_id)
        )
        if head.to == "APPROVED" and not recorded:
            head = self.advance(
                head,
                "BUILDING",
                subject=job.handoff_request_ref,
                job=job.artifact_ref(),
                reason="engineering submission accepted",
            )
        current = head.engineering_job_ref
        if head.to != "BUILDING":
            return
        if current is None:
            # An external build is submitted before it has a job record; a recorded job is over.
            if recorded:
                return
        elif current.artifact_id != job.artifact_id:
            return
        if job.job_state == "SUCCEEDED" and job.output is not None:
            self.advance(
                head,
                "BUILT",
                subject=job.handoff_request_ref,
                job=job.artifact_ref(),
                evidence=(job.output.evidence_bundle_digest or job.output.generated_tree_digest,),
                reason="delivery verified",
            )
        elif job.job_state in ("FAILED", "DEAD_LETTERED"):
            ref = job.handoff_request_ref
            request = self._records.get(self._scope, ref.artifact_id, ref.version, EngineeringHandoffRequest)
            if request is None:
                raise SfxIntegrityError("the handoff request of the job is missing")
            self.advance(
                head,
                "APPROVED",
                subject=request.blueprint_ref,
                job=job.artifact_ref(),
                evidence=(job.canonical_digest,),
                reason="engineering job failed",
            )

    def _append(
        self,
        head: ScenarioLifecycleRecord,
        *,
        event_kind: Literal["TRANSITION", "ARTIFACT_REVISION"],
        to: LifecycleState,
        subject: ArtifactVersionRef,
        reason: str,
        evidence: tuple[str, ...],
        intervention: Intervention,
        binding: str | None,
        job: ArtifactVersionRef | None,
    ) -> ScenarioLifecycleRecord:
        record = ScenarioLifecycleRecord.sealed(
            tenant_id=head.tenant_id,
            workspace_id=head.workspace_id,
            work_item_id=head.work_item_id,
            scenario_id=head.scenario_id,
            artifact_id=head.artifact_id,
            version=head.sequence + 1,
            created_at=self._ports.clock().isoformat(),
            created_by=self._actor,
            event_kind=event_kind,
            sequence=head.sequence + 1,
            previous_record_digest=head.canonical_digest,
            from_state=head.to,
            to=to,
            actor=self._actor,
            intervention_class=intervention,
            subject_artifact_ref=subject,
            evidence_refs=tuple(sorted(set(evidence))),
            decision_binding_ref=binding,
            engineering_job_ref=job,
            legacy_lifecycle_projection=_PROJECTION[to],
            reason=reason,
            door=self._door,
        )
        self._store.append(self._scope, record)
        return record
