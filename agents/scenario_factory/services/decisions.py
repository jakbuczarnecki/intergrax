# © Artur Czarnecki. All rights reserved.

"""The second person's command as the platform review decision (ADR-SFX-002).

The platform decision flow, its human decision record and its durable finalization are
the only record; SFX stores nothing and keeps no approval flag. Every identifier derives
from the approval subject, so a retry finishes the same decision and a restarted host
finds it again.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, fields
from typing import Final

from intergrax.contracts.decision_authorization import (
    DecisionGovernanceDecision,
    DecisionGovernanceDisposition,
    DecisionGovernanceEvaluationInput,
    authoritative_decision_ref,
    decision_execution_action,
    decision_governance_policy_context,
    validate_decision_execution_action_kind,
)
from intergrax.contracts.decision_finalization import decision_finalization_key
from intergrax.contracts.decision_flow_gate import DecisionFlowIdentitySeed, DecisionFlowScope
from intergrax.contracts.decision_human_review import (
    DecisionHumanReviewOutcome,
    DecisionHumanReviewPending,
    DecisionHumanReviewRequest,
)
from intergrax.contracts.decision_record import (
    AuthoritativeAcceptedDecision,
    CandidateDecision,
    DecisionProposalRef,
    candidate_decision_ref,
    validate_decision_artifact_kind,
)
from intergrax.contracts.decision_resolution import AuthoritativeResolutionRecord, DecisionResolution
from intergrax.contracts.decision_revision import decision_revision_policy
from intergrax.contracts.decision_verification import (
    VerificationStageKind,
    VerificationStageOutcome,
    VerificationStageRecord,
    validate_verification_stage_kind,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
    verification_stage_registry,
)
from intergrax.contracts.human_approver import HumanApproverAuthMode, HumanApproverEvidence
from intergrax.runtime.decision_flow import (
    CanonicalDecisionFlowGate,
    DecisionFlowGateCapabilities,
    DecisionFlowGovernanceSpec,
    DecisionFlowHostAction,
    DecisionFlowRequest,
    DecisionFlowResult,
    resume_decision_flow_after_human_review,
)
from intergrax.runtime.decision_human_review import (
    decision_human_review_decision_from_human_record,
    request_decision_human_review,
)
from intergrax.runtime.decision_verification import VerificationPipeline
from intergrax.runtime.execution.active_decision_lifecycle_host import (
    bind_active_decision_lifecycle_host,
    reset_active_decision_lifecycle_host,
)
from intergrax.runtime.execution.decision_artifact_payload_codec import (
    DecisionArtifactPayloadCodecRegistry,
    JsonObjectDecisionArtifactPayloadCodec,
    decision_artifact_payload_codec_registry,
)
from intergrax.runtime.execution.decision_finalization_persistence import (
    DecisionDurableFinalizationDisposition,
    DecisionFinalizationPersistence,
    commit_durable_authoritative_outcome,
)
from intergrax.runtime.execution.decision_lifecycle_host import CanonicalDecisionLifecycleHost
from intergrax.runtime.human.models import HumanDecisionRecord, HumanResponseVerdict
from intergrax.runtime.human.persistence_contract import HumanDecisionPersistence
from intergrax.runtime.human.persistence_errors import HumanDecisionPersistenceConflictError
from intergrax.utils.time_provider import SystemTimeProvider

from ..blueprint.errors import ApprovalError
from ..persistence.approval_subject import (
    ApprovalSubject,
    RecordedRejection,
    approval_identity,
    approval_proposal,
)
from ..persistence.scope import SfxScope

APPROVAL_ARTIFACT_KIND = validate_decision_artifact_kind("sfx.approval")
_STAGE_KIND = validate_verification_stage_kind("sfx.approval.subject_identity")
_RULE_ID = "sfx.approval.human_required"
#: Marks a record whose ``response_text`` is the person's own words.
_STATED: Final = " reason:stated"
#: The fixed text of a decision recorded without a reason; it is nobody's reason.
_UNSTATED: Final = "approved"
_OTHER_VERDICT: Final = {
    HumanResponseVerdict.APPROVE: HumanResponseVerdict.REJECT,
    HumanResponseVerdict.REJECT: HumanResponseVerdict.APPROVE,
}


def approval_payload_codecs() -> DecisionArtifactPayloadCodecRegistry:
    """The codec a host passes to its durable finalization persistence."""
    names = tuple(field.name for field in fields(ApprovalSubject))
    return decision_artifact_payload_codec_registry(
        codecs={APPROVAL_ARTIFACT_KIND: JsonObjectDecisionArtifactPayloadCodec(_fields=names)}
    )


def _human_record_id(proposal: DecisionProposalRef, approver_principal_id: str) -> str:
    wire = json.dumps([str(proposal.identity.decision_id), approver_principal_id], ensure_ascii=True)
    return f"hdec_{hashlib.sha256(wire.encode('ascii')).hexdigest()[:32]}"


@dataclass(frozen=True, slots=True)
class _SubjectIdentityStage:
    """Deterministic check: the candidate is the decision its own subject derives."""

    kind: VerificationStageKind = _STAGE_KIND
    execution_class: VerificationStageExecutionClass = VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate: CandidateDecision[object]) -> VerificationStageRecord:
        payload = candidate.artifact.content
        matches = isinstance(payload, dict) and candidate.identity == approval_identity(ApprovalSubject(**payload))
        return verification_stage_record(
            proposal_ref=candidate_decision_ref(candidate),
            stage=self.kind,
            outcome=VerificationStageOutcome.PASSED if matches else VerificationStageOutcome.CHALLENGED,
        )


@dataclass(frozen=True, slots=True)
class _HumanApprovalRequired:
    """Governance: a person decides; only that person's approval allows."""

    action_subject: str

    def spec(self) -> DecisionFlowGovernanceSpec:
        return DecisionFlowGovernanceSpec(
            action=decision_execution_action(
                kind=validate_decision_execution_action_kind("sfx.approve"),
                subject=self.action_subject,
            ),
            policy_context=decision_governance_policy_context(
                policy_provenance_digest=hashlib.sha256(_RULE_ID.encode("ascii")).hexdigest(),
                matched_rule_ids=(_RULE_ID,),
            ),
            evaluator=self,
        )

    def evaluate(self, *, evaluation_input: DecisionGovernanceEvaluationInput) -> DecisionGovernanceDecision:
        human = evaluation_input.human_review_decision
        if human is None:
            disposition = DecisionGovernanceDisposition.REQUIRE_HUMAN
        elif human.outcome is DecisionHumanReviewOutcome.APPROVED:
            disposition = DecisionGovernanceDisposition.ALLOW
        else:
            disposition = DecisionGovernanceDisposition.DENY
        return DecisionGovernanceDecision(
            disposition=disposition,
            decision_ref=authoritative_decision_ref(evaluation_input.decision),
            action=evaluation_input.action,
            policy_context=evaluation_input.policy_context,
            tenant_id=evaluation_input.decision.identity.tenant_id,
        )


class _CommandIsTheReview:
    """The approve command itself answers the request, so there is nothing to deliver."""

    def request_review(self, request: DecisionHumanReviewRequest) -> DecisionHumanReviewPending:
        return request_decision_human_review(request)


class PlatformApprovalDecisions:
    """Records and reads approval decisions through the platform decision mechanism."""

    def __init__(
        self,
        *,
        human_records: HumanDecisionPersistence,
        finalizations: DecisionFinalizationPersistence,
    ) -> None:
        self._human_records = human_records
        self._finalizations = finalizations

    def recorded_reason(self, proposal: DecisionProposalRef, *, approver_principal_id: str) -> str | None:
        """The words this person gave with their approval, ``None`` when they gave none."""
        record = self._human_records.get_decision(
            _human_record_id(proposal, approver_principal_id), proposal.identity.tenant_id
        )
        if record is None or not _is_decision_by(record, proposal, approver_principal_id, HumanResponseVerdict.APPROVE):
            return None
        if record.response_text == _UNSTATED and not record.notes.endswith(_STATED):
            return None
        return record.response_text

    def rejection(self, proposal: DecisionProposalRef) -> RecordedRejection | None:
        """The final rejection of this proposal, ``None`` unless the platform finalized one."""
        if not _is_rejected(self._outcome(proposal), proposal):
            return None
        identity = proposal.identity
        # Oldest first: a later rejection never replaces the first one's words.
        for record in self._human_records.list_for_task(str(identity.execution.task_id), identity.tenant_id):
            principal_id = record.approver.auth_subject
            if record.decision_id == _human_record_id(proposal, principal_id) and _is_decision_by(
                record, proposal, principal_id, HumanResponseVerdict.REJECT
            ):
                return RecordedRejection(
                    record_id=record.decision_id,
                    principal_id=principal_id,
                    reason=record.response_text,
                    decided_at=record.created_at_utc,
                )
        return None

    def record(
        self, subject: ApprovalSubject, approver: HumanApproverEvidence, reason: str | None = None
    ) -> DecisionProposalRef:
        """Human record, resumed flow, durable commit; the caller has passed every check."""
        proposal = approval_proposal(subject)
        if _is_rejected(self._outcome(proposal), proposal):
            raise ApprovalError(
                "this version was rejected; approve a new version", code="sfx.approval.version_rejected"
            )
        resumed = self._review(subject, approver, HumanResponseVerdict.APPROVE, reason)
        accepted = resumed.accepted_decision
        if (
            resumed.host_action is not DecisionFlowHostAction.CONTINUE
            or resumed.authorization is None
            or accepted is None
        ):
            raise ApprovalError("the decision flow did not allow it", code="sfx.approval.decision_refused")
        self._commit(proposal, accepted)
        return proposal

    def reject(self, subject: ApprovalSubject, approver: HumanApproverEvidence, reason: str) -> RecordedRejection:
        """The same flow with a rejecting person; the platform finalizes ``REJECTED``."""
        proposal = approval_proposal(subject)
        outcome = self._outcome(proposal)
        if isinstance(outcome, AuthoritativeAcceptedDecision):
            raise ApprovalError("this version is already approved", code="sfx.approval.already_approved")
        if outcome is not None:
            first = self.rejection(proposal)
            if first is not None and first.principal_id == approver.auth_subject:
                return first
            raise ApprovalError("this version is already rejected", code="sfx.approval.version_rejected")
        resumed = self._review(subject, approver, HumanResponseVerdict.REJECT, reason)
        rejected = resumed.resolution_record
        if resumed.host_action is not DecisionFlowHostAction.BLOCK or rejected is None:
            raise ApprovalError("the decision flow did not record it", code="sfx.approval.decision_refused")
        self._commit(proposal, rejected)
        recorded = self.rejection(proposal)
        if recorded is None:
            raise ApprovalError("the rejection is not on record", code="sfx.approval.decision_conflict")
        return recorded

    def _outcome(self, proposal: DecisionProposalRef) -> object:
        state = self._finalizations.load_guard_state(key=decision_finalization_key(proposal.identity))
        return None if state is None else state.authoritative_outcome

    def _commit(
        self,
        proposal: DecisionProposalRef,
        outcome: AuthoritativeAcceptedDecision[object] | AuthoritativeResolutionRecord,
    ) -> None:
        committed = commit_durable_authoritative_outcome(
            self._finalizations,
            key=decision_finalization_key(proposal.identity),
            requested_outcome=outcome,
        )
        if committed.disposition is not DecisionDurableFinalizationDisposition.CONFLICT:
            return
        # Another decision won the race; say which one.
        if isinstance(outcome, AuthoritativeAcceptedDecision):
            raise ApprovalError("this version was rejected meanwhile", code="sfx.approval.version_rejected")
        if _is_rejected(self._outcome(proposal), proposal):
            raise ApprovalError("this version was rejected meanwhile", code="sfx.approval.version_rejected")
        raise ApprovalError("this version was approved meanwhile", code="sfx.approval.already_approved")

    def _review(
        self,
        subject: ApprovalSubject,
        approver: HumanApproverEvidence,
        verdict: HumanResponseVerdict,
        reason: str | None,
    ) -> DecisionFlowResult[object]:
        identity = approval_identity(subject)
        gate: CanonicalDecisionFlowGate[object] = CanonicalDecisionFlowGate(
            capabilities=DecisionFlowGateCapabilities(
                verification_pipeline=VerificationPipeline(
                    registry=verification_stage_registry(
                        (
                            VerificationStageRegistration(
                                kind=_STAGE_KIND,
                                stage=_SubjectIdentityStage(),
                                required=True,
                            ),
                        )
                    )
                ),
                revision_policy=decision_revision_policy(max_revisions=0),
                scopes=frozenset({DecisionFlowScope.UAEP_STEP}),
                governance_spec=_HumanApprovalRequired(subject.approval_kind.lower()).spec(),
                human_review_port=_CommandIsTheReview(),
                request_human_on_revision_exhausted=False,
            )
        )
        token = bind_active_decision_lifecycle_host(CanonicalDecisionLifecycleHost())
        try:
            pending = asyncio.run(
                gate.evaluate(
                    DecisionFlowRequest(
                        identity_seed=DecisionFlowIdentitySeed(
                            scope=identity.scope,
                            tenant_id=identity.tenant_id,
                            execution=identity.execution,
                            decision_id=identity.decision_id,
                        ),
                        artifact_kind=APPROVAL_ARTIFACT_KIND,
                        payload=subject.payload(),
                        flow_scope=DecisionFlowScope.UAEP_STEP,
                    )
                )
            )
            review = pending.human_review_pending
            if pending.host_action is not DecisionFlowHostAction.PENDING_HUMAN or review is None:
                raise ApprovalError("the flow did not ask for a person", code="sfx.approval.decision_refused")
            record = self._human_record(approval_proposal(subject), subject, approver, verdict, reason)
            return resume_decision_flow_after_human_review(
                gate=gate,
                pending_result=pending,
                decision=decision_human_review_decision_from_human_record(request=review.request, record=record),
            ).result
        finally:
            reset_active_decision_lifecycle_host(token)

    def is_approved(
        self,
        scope: SfxScope,
        proposal: DecisionProposalRef,
        *,
        subject: ApprovalSubject,
        approver_principal_id: str,
    ) -> bool:
        """Final, of exactly this subject, and answered by the person who made the binding."""
        if (subject.tenant_id, subject.workspace_id) != (scope.tenant_id, scope.workspace_id):
            return False
        if proposal != approval_proposal(subject):
            return False
        identity = proposal.identity
        state = self._finalizations.load_guard_state(key=decision_finalization_key(identity))
        outcome = None if state is None else state.authoritative_outcome
        if (
            not isinstance(outcome, AuthoritativeAcceptedDecision)
            or outcome.identity != identity
            or outcome.artifact.kind != APPROVAL_ARTIFACT_KIND
            or outcome.artifact.content != subject.payload()
        ):
            return False
        record = self._human_records.get_decision(_human_record_id(proposal, approver_principal_id), identity.tenant_id)
        return record is not None and _is_decision_by(
            record, proposal, approver_principal_id, HumanResponseVerdict.APPROVE
        )

    def _human_record(
        self,
        proposal: DecisionProposalRef,
        subject: ApprovalSubject,
        approver: HumanApproverEvidence,
        verdict: HumanResponseVerdict,
        reason: str | None,
    ) -> HumanDecisionRecord:
        """Insert once; a retry reads the record the first attempt wrote."""
        record_id = _human_record_id(proposal, approver.auth_subject)
        tenant_id = proposal.identity.tenant_id
        record = self._human_records.get_decision(record_id, tenant_id)
        if record is None:
            execution = proposal.identity.execution
            notes = f"{subject.approval_kind} {subject.artifact_id} v{subject.version} {subject.digest}"
            try:
                record = self._human_records.record(
                    HumanDecisionRecord(
                        decision_id=record_id,
                        task_id=str(execution.task_id),
                        run_id=str(execution.run_id),
                        tenant_id=tenant_id,
                        user_id=approver.user_id,
                        approver=approver,
                        verdict=verdict,
                        response_text=_UNSTATED if reason is None else reason,
                        created_at_utc=SystemTimeProvider.utc_now().isoformat(),
                        notes=notes if reason is None else notes + _STATED,
                    )
                )
            except HumanDecisionPersistenceConflictError:
                record = self._human_records.get_decision(record_id, tenant_id)
        if record is not None and _is_decision_by(record, proposal, approver.auth_subject, _OTHER_VERDICT[verdict]):
            # An interrupted command left the person's answer without its final decision.
            raise ApprovalError(
                "this person already answered the other way; repeat that decision to finish it",
                code="sfx.approval.decision_pending",
            )
        if record is None or not _is_decision_by(record, proposal, approver.auth_subject, verdict):
            raise ApprovalError("the human record does not match", code="sfx.approval.decision_conflict")
        return record


def _is_rejected(outcome: object, proposal: DecisionProposalRef) -> bool:
    return (
        isinstance(outcome, AuthoritativeResolutionRecord)
        and outcome.identity == proposal.identity
        and outcome.resolution is DecisionResolution.REJECTED
    )


def _is_decision_by(
    record: HumanDecisionRecord,
    proposal: DecisionProposalRef,
    principal_id: str,
    verdict: HumanResponseVerdict,
) -> bool:
    approver = record.approver
    return (
        record.verdict is verdict
        and record.task_id == str(proposal.identity.execution.task_id)
        and record.tenant_id == proposal.identity.tenant_id
        and approver is not None
        and approver.tenant_id == proposal.identity.tenant_id
        and approver.auth_subject == principal_id
        and approver.auth_mode is HumanApproverAuthMode.IDENTITY_PROVIDER
    )
