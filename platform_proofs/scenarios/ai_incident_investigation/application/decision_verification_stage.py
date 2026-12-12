# © Artur Czarnecki. All rights reserved.

"""Scenario-owned deterministic Decision verification stage for completion alignment.

The stage only issues a challenge; revision and acceptance remain owned by the platform
Decision System.
"""

from __future__ import annotations

from dataclasses import dataclass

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
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageRegistration,
)
from intergrax.contracts.evidence_claims import ClaimResolution, EvidenceClaimSet
from platform_proofs.scenarios.ai_incident_investigation.application.completion_alignment import (
    SUPPORTED_DIAGNOSIS_WITHOUT_SUPPORTED_STATE_ERROR,
    UNRESOLVED_WITH_SUPPORTED_DIAGNOSIS_ERROR,
)
from platform_proofs.scenarios.ai_incident_investigation.application.execution_payload import (
    domain_payload_from_execution,
)
from platform_proofs.scenarios.ai_incident_investigation.application.incident_reasoning import (
    parse_claim_hypothesis_bindings,
)
from platform_proofs.scenarios.ai_incident_investigation.application.scenario_contract import (
    COMPLETION_SUPPORTED_DIAGNOSIS,
    COMPLETION_UNRESOLVED,
)
from platform_proofs.scenarios.ai_incident_investigation.application.validation import (
    apply_critic_claim_resolutions,
)

COMPLETION_ALIGNMENT_STAGE_KIND = "scenario.incident.completion_alignment"
COMPLETION_ALIGNMENT_REQUIREMENT_CODE = "scenario.incident.supported_diagnosis_requires_supported_claim"
COMPLETION_ALIGNMENT_UNRESOLVED_REQUIREMENT_CODE = "scenario.incident.unresolved_completion_requires_no_supported_claim"
COMPLETION_ALIGNMENT_REQUIREMENT_CODES = (
    COMPLETION_ALIGNMENT_REQUIREMENT_CODE,
    COMPLETION_ALIGNMENT_UNRESOLVED_REQUIREMENT_CODE,
)
_FINDING_CODE = "scenario.incident.completion_misaligned"
# The graph runner hands each finding message to the revised node as ``critic_feedback``; the investigator
# builds its typed alignment revision context only from these exact validation error codes.
_UNRESOLVED_FINDING_MESSAGE = UNRESOLVED_WITH_SUPPORTED_DIAGNOSIS_ERROR
_FINDING_MESSAGE = SUPPORTED_DIAGNOSIS_WITHOUT_SUPPORTED_STATE_ERROR


def _has_supported_claim(payload: dict[str, object]) -> bool:
    claim_set = EvidenceClaimSet.model_validate(dict(payload.get("claim_set", {})))
    resolved = apply_critic_claim_resolutions(
        claim_set,
        payload,
        bindings=parse_claim_hypothesis_bindings(payload.get("claim_hypothesis_bindings")),
    )
    return any(claim.resolution is ClaimResolution.SUPPORTED for claim in resolved.claims)


@dataclass(frozen=True, slots=True)
class CompletionAlignmentVerificationStage:
    kind: str = COMPLETION_ALIGNMENT_STAGE_KIND
    execution_class: VerificationStageExecutionClass = VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate):  # type: ignore[no-untyped-def]
        proposal_ref = candidate_decision_ref(candidate)
        stage = validate_verification_stage_kind(self.kind)
        payload = domain_payload_from_execution(candidate.artifact.content)
        mode = str(payload.get("completion_mode", ""))
        if "claim_set" in payload and mode == COMPLETION_SUPPORTED_DIAGNOSIS and not _has_supported_claim(payload):
            return verification_stage_record(
                proposal_ref=proposal_ref,
                stage=stage,
                outcome=VerificationStageOutcome.CHALLENGED,
                challenge=verification_challenge(
                    proposal_ref=proposal_ref,
                    stage=stage,
                    requirement_code=validate_verification_requirement_code(COMPLETION_ALIGNMENT_REQUIREMENT_CODE),
                    finding=verification_finding(
                        code=validate_verification_finding_code(_FINDING_CODE),
                        message=_FINDING_MESSAGE,
                    ),
                ),
            )
        if "claim_set" in payload and mode == COMPLETION_UNRESOLVED and _has_supported_claim(payload):
            return verification_stage_record(
                proposal_ref=proposal_ref,
                stage=stage,
                outcome=VerificationStageOutcome.CHALLENGED,
                challenge=verification_challenge(
                    proposal_ref=proposal_ref,
                    stage=stage,
                    requirement_code=validate_verification_requirement_code(
                        COMPLETION_ALIGNMENT_UNRESOLVED_REQUIREMENT_CODE
                    ),
                    finding=verification_finding(
                        code=validate_verification_finding_code(_FINDING_CODE),
                        message=_UNRESOLVED_FINDING_MESSAGE,
                    ),
                ),
            )
        return verification_stage_record(
            proposal_ref=proposal_ref,
            stage=stage,
            outcome=VerificationStageOutcome.PASSED,
        )


def completion_alignment_stage_registration() -> VerificationStageRegistration:
    return VerificationStageRegistration(
        kind=validate_verification_stage_kind(COMPLETION_ALIGNMENT_STAGE_KIND),
        stage=CompletionAlignmentVerificationStage(),
        required=True,
    )
