# © Artur Czarnecki. All rights reserved.

"""AHI promotion authority: one scope-bound decision for proposal, gates, approval, tenant and version.

AHS-XP-04 (AHI-PROMOTION-AUTHORITY-INTEGRITY). The decision is the single value an apply
needs; it is issued by AHI-owned code and re-verified at mutation time.

ADAS-facing port (consumed by AHS-W6-01, not implemented here):
``AdaptationExecutor.decide_promotion(...)`` returns a ``PromotionDecision`` or raises; the
caller passes it back to ``AdaptationExecutor.apply(..., decision=...)``. A caller cannot
construct authority: the envelope gate is re-evaluated, ``passed_all_gates`` is cross-checked
against the gate results (the gate flags default to not passed), and the package must equal the
package AHI itself issued and recorded (``IssuedPackageLedger``), so a self-built consistent
package is refused. A package changed after the decision is refused (digest), and a human
decision that is required but not recorded (or has no approval store) fails closed.

AHS-W6-01/02/04: ``AhiCandidatePromotionAuthority`` is the only path that moves a design candidate
through shadow, canary and activation. It re-checks stage evidence and a durable Governance stage
approval bound to the whole submission, so a caller-built value or reference grants nothing.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intergrax.contracts.canonical_payload_hash import canonical_json_bytes
from intergrax.runtime.adaptive.adaptation_models import AdaptationProposalPackage
from intergrax.runtime.adaptive.canary_traffic import should_route_canary_traffic
from intergrax.runtime.adaptive.contracts import (
    ProfileArtifactType,
    ProfileVersionRecord,
    ProfileVersionStatus,
)
from intergrax.runtime.adaptive.policy_learning_approval import (
    PolicyLearningApprovalRequiredError,
    PolicyLearningApprovalStore,
)
from intergrax.runtime.adaptive.profile_lifecycle import ProfileVersionLifecycleManager
from intergrax.runtime.adaptive.profile_mutation_store import AdaptiveProfileMutationStore
from intergrax.runtime.adaptive.profile_pointer_store import (
    ProfileActivePointerStore,
    effective_active_pointer,
)
from intergrax.runtime.adaptive.profile_promotion import (
    ProfilePromotionEvidenceBundle,
    ProfilePromotionStage,
    evaluate_profile_promotion,
)
from intergrax.runtime.adaptive.profile_version_store import ProfileVersionStore
from intergrax.runtime.adaptive.proposal_store import ProposalStore
from intergrax.runtime.architecture.adaptive_governance import AdaptiveLoopKind, evaluate_bounded_adaptive_loop
from intergrax.runtime.governance.contracts.stage_approval import (
    StageApproval,
    StageApprovalError,
    StageApprovalLookupPort,
    StageApprovalScope,
    StageApprovalStage,
)

_LEDGER_SCAN_LIMIT = 1_000_000


class IssuedPackageLedger(Protocol):
    """AHI-owned record of the packages the governance pipeline issued."""

    def get_issued(self, proposal_id: str, *, tenant_id: str, task_class: str) -> AdaptationProposalPackage | None: ...


class ProposalStoreIssuedLedger:
    """Ledger view over the proposal run store the adaptation engine appends to."""

    def __init__(self, proposal_store: ProposalStore) -> None:
        self._store = proposal_store

    def get_issued(self, proposal_id: str, *, tenant_id: str, task_class: str) -> AdaptationProposalPackage | None:
        found: AdaptationProposalPackage | None = None
        for run in self._store.list_runs(tenant_id=tenant_id, limit=_LEDGER_SCAN_LIMIT):
            if run.task_class != task_class:
                continue
            for package in run.packages:
                if package.proposal_id == proposal_id:
                    found = package
        return found


def require_issued_package(
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    task_class: str,
    ledger: IssuedPackageLedger | None,
) -> None:
    """Refuse a package that AHI did not issue for this tenant and task class (or that differs from it)."""
    if ledger is None:
        raise ValueError("Cannot verify proposal gates: no issued-package ledger is configured")
    issued = ledger.get_issued(package.proposal_id, tenant_id=tenant_id, task_class=task_class)
    if issued is None:
        raise ValueError(f"Proposal '{package.proposal_id}' was not issued by the governance pipeline")
    if package_digest(issued) != package_digest(package):
        raise ValueError(f"Proposal '{package.proposal_id}' differs from the package issued by governance")
    if not gates_actually_passed(issued):
        raise ValueError("Cannot apply a proposal that failed governance gates")


class PromotionDecision(BaseModel):
    """Frozen decision binding proposal, gates, approval, tenant, task class and exact version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str
    package_digest: str
    tenant_id: str
    task_class: str
    artifact_type: ProfileArtifactType
    version_id: str
    gates_passed: bool
    human_decision_required: bool
    human_decision_recorded: bool


def package_digest(package: AdaptationProposalPackage) -> str:
    return hashlib.sha256(package.model_dump_json().encode("utf-8")).hexdigest()


def gates_actually_passed(package: AdaptationProposalPackage) -> bool:
    """Recompute the gate verdict; the envelope gate is re-evaluated, the stored flag alone is never trusted."""
    envelope_passed = evaluate_bounded_adaptive_loop(package.candidate.proposal).passed
    recomputed = (
        envelope_passed
        and package.envelope_gate.passed
        and package.capability_gate_passed
        and package.golden_scenario_gate_passed
    )
    return bool(package.passed_all_gates and recomputed)


def human_decision_required(package: AdaptationProposalPackage) -> bool:
    envelope = package.candidate.proposal.envelope
    return envelope.requires_human_approval or envelope.kind == AdaptiveLoopKind.POLICY_LEARNING


def _require_human_decision(
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    approval_store: PolicyLearningApprovalStore | None,
) -> bool:
    """Return True when a required human decision is recorded; raise when it is required and absent."""
    if not human_decision_required(package):
        return False
    if approval_store is None or not approval_store.is_approved(package.proposal_id, tenant_id=tenant_id):
        raise PolicyLearningApprovalRequiredError(
            f"Proposal '{package.proposal_id}' requires a recorded human decision before apply"
        )
    return True


def issue_promotion_decision(
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
    version_id: str,
    approval_store: PolicyLearningApprovalStore | None,
) -> PromotionDecision:
    if not gates_actually_passed(package):
        raise ValueError("Cannot apply a proposal that failed governance gates")
    recorded = _require_human_decision(package, tenant_id=tenant_id, approval_store=approval_store)
    return PromotionDecision(
        proposal_id=package.proposal_id,
        package_digest=package_digest(package),
        tenant_id=tenant_id,
        task_class=task_class,
        artifact_type=artifact_type,
        version_id=version_id,
        gates_passed=True,
        human_decision_required=human_decision_required(package),
        human_decision_recorded=recorded,
    )


def verify_promotion_decision(
    decision: PromotionDecision,
    package: AdaptationProposalPackage,
    *,
    tenant_id: str,
    task_class: str,
    artifact_type: ProfileArtifactType,
    version_id: str,
    approval_store: PolicyLearningApprovalStore | None,
) -> None:
    """Refuse unless the decision still matches the package, the scope and the exact version."""
    if not decision.gates_passed or not gates_actually_passed(package):
        raise ValueError("Cannot apply a proposal that failed governance gates")
    if decision.proposal_id != package.proposal_id or decision.package_digest != package_digest(package):
        raise ValueError("Promotion decision does not match the proposal package")
    if decision.tenant_id != tenant_id:
        raise ValueError(f"Promotion decision tenant mismatch: decided {decision.tenant_id!r}, got {tenant_id!r}")
    if decision.task_class != task_class:
        raise ValueError(f"Promotion decision task_class mismatch: decided {decision.task_class!r}, got {task_class!r}")
    if decision.artifact_type != artifact_type:
        raise ValueError("Promotion decision artifact_type mismatch")
    if decision.version_id != version_id:
        raise ValueError(f"Promotion decision version mismatch: decided {decision.version_id!r}, got {version_id!r}")
    _require_human_decision(package, tenant_id=tenant_id, approval_store=approval_store)


def require_issued_proposal(
    proposal_id: str,
    *,
    tenant_id: str,
    task_class: str,
    ledger: IssuedPackageLedger | None,
) -> AdaptationProposalPackage:
    """Return the package AHI issued for this scope, or refuse (used where no package is passed)."""
    if ledger is None:
        raise ValueError("Cannot verify proposal gates: no issued-package ledger is configured")
    issued = ledger.get_issued(proposal_id, tenant_id=tenant_id, task_class=task_class)
    if issued is None:
        raise ValueError(f"Proposal '{proposal_id}' was not issued by the governance pipeline")
    if not gates_actually_passed(issued):
        raise ValueError("Cannot promote a proposal that failed governance gates")
    return issued


_STATUSES_OF_STAGE: dict[ProfilePromotionStage, tuple[ProfileVersionStatus, ProfileVersionStatus]] = {
    ProfilePromotionStage.SHADOW: (ProfileVersionStatus.DRAFT, ProfileVersionStatus.SHADOW),
    ProfilePromotionStage.CANARY: (ProfileVersionStatus.SHADOW, ProfileVersionStatus.CANARY),
    ProfilePromotionStage.PRODUCTION: (ProfileVersionStatus.CANARY, ProfileVersionStatus.ACTIVE),
}


class PromotionAuthorityRefusedError(ValueError):
    """The AHI authority refused a candidate promotion step (fail closed)."""


class CandidatePromotionSubmission(BaseModel):
    """One stage of one candidate version, with the stage evidence, as submitted to the authority."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    submission_id: str = Field(min_length=1)
    stage: ProfilePromotionStage
    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    task_class: str = Field(min_length=1)
    artifact_type: ProfileArtifactType
    version_id: str = Field(min_length=1)
    baseline_version_id: str = Field(min_length=1)
    payload_digest: str = Field(min_length=1)
    requested_by: str = Field(min_length=1)
    evidence: ProfilePromotionEvidenceBundle
    canary_traffic_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    canary_tenant_allowlist: tuple[str, ...] = ()


class _CanaryAllocation(BaseModel):
    """Recorded canary allocation: the approved submission and the reference of its approval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    approval_reference: str = Field(min_length=1, repr=False)
    submission: CandidatePromotionSubmission


def artifact_payload_digest(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(payload))).hexdigest()


def promotion_evidence_digest(evidence: ProfilePromotionEvidenceBundle) -> str:
    """Stable digest of the evidence: independent of the order of the report references."""
    body = evidence.model_dump(mode="json")
    body["evaluation_report_refs"] = sorted(body["evaluation_report_refs"])
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def candidate_approval_scope(submission: CandidatePromotionSubmission) -> StageApprovalScope:
    """The Governance scope a human must approve; it binds every submitted field, evidence included."""
    body = submission.model_dump(mode="json", exclude={"evidence"})
    body["evidence_digest"] = promotion_evidence_digest(submission.evidence)
    digest = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    return StageApprovalScope(
        tenant_id=submission.tenant_id,
        workspace_id=submission.workspace_id,
        artifact_id=f"{submission.artifact_type.value}:{digest}",
        version_id=submission.version_id,
        stage=StageApprovalStage(submission.stage.value),
    )


def _fold_person(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _same_person(first: str, second: str) -> bool:
    """Identity comparison for the self-approval refusal only (trim, NFKC, casefold).

    Equal in behaviour to ``_same_person`` of ``sqlite_stage_approval_store`` (a test pins it). It only
    refuses more than an exact comparison.
    """
    return first == second or _fold_person(first) == _fold_person(second)


@dataclass(frozen=True)
class AhiCandidatePromotionAuthority:
    """AHI-owned owner of every candidate status transition, activation and restore.

    ``approvals`` is the Governance durable approval lookup; without it nothing is granted.
    """

    profile_store: ProfileVersionStore
    pointer_store: ProfileActivePointerStore
    mutation_store: AdaptiveProfileMutationStore
    approvals: StageApprovalLookupPort | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def verify(
        self,
        submission: CandidatePromotionSubmission,
        *,
        approval_reference: str,
        requester_identities: tuple[str, ...] = (),
    ) -> StageApproval:
        """Refuse unless the stage evidence is complete and a live approval binds this submission."""
        evidence = submission.evidence
        source, target = _STATUSES_OF_STAGE[submission.stage]
        if (evidence.version_id, evidence.source_status, evidence.target_status) != (
            submission.version_id,
            source,
            target,
        ):
            raise PromotionAuthorityRefusedError("evidence is bound to a different version or stage")
        if submission.stage is ProfilePromotionStage.CANARY and not (
            submission.canary_traffic_percent > 0.0 and submission.canary_tenant_allowlist
        ):
            raise PromotionAuthorityRefusedError("canary without an approved percentage and tenant allow-list")
        verdict = evaluate_profile_promotion(evidence)
        if not verdict.approved:
            raise PromotionAuthorityRefusedError("; ".join(verdict.reasons))
        if self.approvals is None or not approval_reference:
            raise PromotionAuthorityRefusedError("no durable Governance approval for this submission")
        try:
            approval = self.approvals.verify(approval_reference, candidate_approval_scope(submission), now=self.clock())
        except StageApprovalError as error:
            raise PromotionAuthorityRefusedError(str(error)) from error
        if approval.requested_by != submission.requested_by:
            raise PromotionAuthorityRefusedError("approval was requested by a different principal")
        requesters = (submission.requested_by, *requester_identities)
        if any(_same_person(approval.approver_id, other) for other in requesters):
            raise PromotionAuthorityRefusedError("self-approval is not allowed")
        return approval

    def apply(
        self,
        submission: CandidatePromotionSubmission,
        *,
        approval_reference: str,
        requester_identities: tuple[str, ...] = (),
    ) -> None:
        """Perform the approved stage. A repeat of an applied submission changes nothing."""
        self.verify(
            submission,
            approval_reference=approval_reference,
            requester_identities=requester_identities,
        )
        record = self._require_approved_version(submission)
        target = _STATUSES_OF_STAGE[submission.stage][1]
        # The store would walk a shadow version through canary by itself; only a repeat finds it active.
        if submission.stage is ProfilePromotionStage.PRODUCTION and record.status not in (
            ProfileVersionStatus.CANARY,
            ProfileVersionStatus.ACTIVE,
        ):
            raise PromotionAuthorityRefusedError("production without a preceding canary")
        if submission.stage is ProfilePromotionStage.CANARY:
            # Recorded before the transition: a canary version is never without its bounds.
            allocation = _CanaryAllocation(approval_reference=approval_reference, submission=submission)
            self.profile_store.save_canary_allocation(
                submission.version_id,
                workspace_id=submission.workspace_id,
                allocation_json=allocation.model_dump_json(),
            )
        if submission.stage is ProfilePromotionStage.PRODUCTION:
            self.mutation_store.commit_workspace_apply(
                tenant_id=submission.tenant_id,
                workspace_id=submission.workspace_id,
                task_class=submission.task_class,
                artifact_type=submission.artifact_type,
                target_version_id=submission.version_id,
                expected_active_version_id=submission.baseline_version_id,
                operation_id=submission.submission_id,
            )
            self._require_approved_version(submission)
        elif record.status is not target:
            ProfileVersionLifecycleManager(self.profile_store).transition(submission.version_id, target=target)

    def _require_approved_version(self, submission: CandidatePromotionSubmission) -> ProfileVersionRecord:
        record = self.profile_store.get(submission.version_id)
        if record is None or (
            record.tenant_id,
            record.task_class,
            record.artifact_type,
            record.parent_version_id,
            artifact_payload_digest(record.artifact_payload),
        ) != (
            submission.tenant_id,
            submission.task_class,
            submission.artifact_type,
            submission.baseline_version_id,
            submission.payload_digest,
        ):
            raise PromotionAuthorityRefusedError("version differs from the approved submission")
        return record

    def authorizes_canary(
        self,
        record: ProfileVersionRecord,
        *,
        tenant_id: str,
        workspace_id: str,
        routing_key: str,
    ) -> bool:
        """Whether a recorded, still approved allocation of this workspace covers this request."""
        stored = self.profile_store.canary_allocations(record.version_id).get(workspace_id)
        if stored is None or self.approvals is None:
            return False
        try:
            allocation = _CanaryAllocation.model_validate_json(stored)
            submission = allocation.submission
            if (submission.stage, submission.tenant_id, submission.workspace_id, submission.version_id) != (
                ProfilePromotionStage.CANARY,
                tenant_id,
                workspace_id,
                record.version_id,
            ):
                return False
            if self._require_approved_version(submission).status is not ProfileVersionStatus.CANARY:
                return False
            pointer = effective_active_pointer(
                self.pointer_store,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                task_class=submission.task_class,
                artifact_type=submission.artifact_type,
            )
            if pointer is None or pointer.active_version_id != submission.baseline_version_id:
                return False
            self.approvals.verify(allocation.approval_reference, candidate_approval_scope(submission), now=self.clock())
        except (ValidationError, PromotionAuthorityRefusedError, StageApprovalError):
            return False
        return should_route_canary_traffic(
            tenant_id=tenant_id,
            routing_key=routing_key,
            canary_tenant_allowlist=list(submission.canary_tenant_allowlist),
            canary_traffic_percent=submission.canary_traffic_percent,
        )

    def withdraw_canary(
        self,
        *,
        tenant_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        version_id: str,
        baseline_version_id: str,
    ) -> None:
        """Stop a canary: the version returns to draft, the active pointer never moved.

        It only reduces exposure, so it needs no new approval.
        """
        record = self.profile_store.get(version_id)
        if record is None or (
            record.tenant_id,
            record.task_class,
            record.artifact_type,
            record.parent_version_id,
        ) != (tenant_id, task_class, artifact_type, baseline_version_id):
            raise PromotionAuthorityRefusedError("no canary version of this lineage")
        if record.status is ProfileVersionStatus.CANARY:
            ProfileVersionLifecycleManager(self.profile_store).transition(version_id, target=ProfileVersionStatus.DRAFT)

    def restore(
        self,
        *,
        tenant_id: str,
        workspace_id: str,
        task_class: str,
        artifact_type: ProfileArtifactType,
        version_id: str,
        operation_id: str,
    ) -> None:
        """Restore the recorded previous version of one activation.

        It moves only from ``version_id`` to the version recorded before it, so it needs no new approval.
        """
        scope = {"tenant_id": tenant_id, "task_class": task_class, "artifact_type": artifact_type}
        if self.pointer_store.get_pointer(**scope, workspace_id=workspace_id) is None:
            # Activated tenant-wide, before workspace overrides existed.
            self.mutation_store.commit_rollback(**scope, expected_active_version_id=version_id)
        else:
            self.mutation_store.commit_workspace_rollback(
                **scope,
                workspace_id=workspace_id,
                expected_active_version_id=version_id,
                operation_id=operation_id,
            )
