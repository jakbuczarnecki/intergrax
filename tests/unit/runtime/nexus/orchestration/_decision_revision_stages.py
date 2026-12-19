# © Artur Czarnecki. All rights reserved.

"""Verification stages and a human review port for Decision revision-loop tests."""

from __future__ import annotations

from dataclasses import dataclass

from intergrax.contracts.decision_human_review import DecisionHumanReviewPending
from intergrax.contracts.decision_record import candidate_decision_ref
from intergrax.contracts.decision_verification import (
    VerificationStageOutcome,
    validate_verification_finding_code,
    validate_verification_requirement_code,
    validate_verification_stage_kind,
    verification_challenge,
    verification_finding,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import VerificationStageExecutionClass


@dataclass(frozen=True, slots=True)
class PassedStage:
    kind: str
    execution_class: VerificationStageExecutionClass = VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate):
        return verification_stage_record(
            proposal_ref=candidate_decision_ref(candidate),
            stage=validate_verification_stage_kind(self.kind),
            outcome=VerificationStageOutcome.PASSED,
        )


@dataclass(frozen=True, slots=True)
class ChallengedStage:
    kind: str
    execution_class: VerificationStageExecutionClass = VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate):
        proposal_ref = candidate_decision_ref(candidate)
        finding = verification_finding(
            code=validate_verification_finding_code("verification.test.challenged"),
            message="challenged",
        )
        return verification_stage_record(
            proposal_ref=proposal_ref,
            stage=validate_verification_stage_kind(self.kind),
            outcome=VerificationStageOutcome.CHALLENGED,
            challenge=verification_challenge(
                proposal_ref=proposal_ref,
                stage=validate_verification_stage_kind(self.kind),
                requirement_code=validate_verification_requirement_code(
                    "verification.test.requirement",
                ),
                finding=finding,
            ),
        )


@dataclass(slots=True)
class RecordingHumanReviewPort:
    pending: DecisionHumanReviewPending | None = None

    def request_review(self, request):
        from intergrax.runtime.decision_human_review import request_decision_human_review

        self.pending = request_decision_human_review(request)
        return self.pending
