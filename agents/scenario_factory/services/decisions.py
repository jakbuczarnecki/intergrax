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
from ..persistence.approval_subject import ApprovalSubject, approval_identity, approval_proposal
from ..persistence.scope import SfxScope

APPROVAL_ARTIFACT_KIND = validate_decision_artifact_kind("sfx.approval")
_STAGE_KIND = validate_verification_stage_kind("sfx.approval.subject_identity")
_RULE_ID = "sfx.approval.human_required"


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
        """The words stored with this person's approval, ``None`` when there is no such record."""
        record = self._human_records.get_decision(
            _human_record_id(proposal, approver_principal_id), proposal.identity.tenant_id
        )
        if record is None or not _is_approval_by(record, proposal, approver_principal_id):
            return None
        return record.response_text

    def record(self, subject: ApprovalSubject, approver: HumanApproverEvidence) -> DecisionProposalRef:
        """Human record, resumed flow, durable commit; the caller has passed every check."""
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
            proposal = approval_proposal(subject)
            record = self._human_record(proposal, subject, approver)
            resumed = resume_decision_flow_after_human_review(
                gate=gate,
                pending_result=pending,
                decision=decision_human_review_decision_from_human_record(request=review.request, record=record),
            ).result
        finally:
            reset_active_decision_lifecycle_host(token)
        accepted = resumed.accepted_decision
        if (
            resumed.host_action is not DecisionFlowHostAction.CONTINUE
            or resumed.authorization is None
            or accepted is None
        ):
            raise ApprovalError("the decision flow did not allow it", code="sfx.approval.decision_refused")
        committed = commit_durable_authoritative_outcome(
            self._finalizations,
            key=decision_finalization_key(identity),
            requested_outcome=accepted,
        )
        if committed.disposition is DecisionDurableFinalizationDisposition.CONFLICT:
            raise ApprovalError("another outcome is already final", code="sfx.approval.decision_conflict")
        return proposal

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
        return record is not None and _is_approval_by(record, proposal, approver_principal_id)

    def _human_record(
        self,
        proposal: DecisionProposalRef,
        subject: ApprovalSubject,
        approver: HumanApproverEvidence,
    ) -> HumanDecisionRecord:
        """Insert once; a retry reads the record the first attempt wrote."""
        record_id = _human_record_id(proposal, approver.auth_subject)
        tenant_id = proposal.identity.tenant_id
        record = self._human_records.get_decision(record_id, tenant_id)
        if record is None:
            execution = proposal.identity.execution
            try:
                record = self._human_records.record(
                    HumanDecisionRecord(
                        decision_id=record_id,
                        task_id=str(execution.task_id),
                        run_id=str(execution.run_id),
                        tenant_id=tenant_id,
                        user_id=approver.user_id,
                        approver=approver,
                        verdict=HumanResponseVerdict.APPROVE,
                        response_text="approved",
                        created_at_utc=SystemTimeProvider.utc_now().isoformat(),
                        notes=f"{subject.approval_kind} {subject.artifact_id} v{subject.version} {subject.digest}",
                    )
                )
            except HumanDecisionPersistenceConflictError:
                record = self._human_records.get_decision(record_id, tenant_id)
        if record is None or not _is_approval_by(record, proposal, approver.auth_subject):
            raise ApprovalError("the human record does not match", code="sfx.approval.decision_conflict")
        return record


def _is_approval_by(record: HumanDecisionRecord, proposal: DecisionProposalRef, principal_id: str) -> bool:
    approver = record.approver
    return (
        record.verdict is HumanResponseVerdict.APPROVE
        and record.task_id == str(proposal.identity.execution.task_id)
        and record.tenant_id == proposal.identity.tenant_id
        and approver is not None
        and approver.tenant_id == proposal.identity.tenant_id
        and approver.auth_subject == principal_id
        and approver.auth_mode is HumanApproverAuthMode.IDENTITY_PROVIDER
    )
