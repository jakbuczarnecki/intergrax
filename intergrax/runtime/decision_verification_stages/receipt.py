# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Deterministic verification of receipts and references cited by an artifact (IIS-W6-07)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.decision_record import (
    CandidateDecision,
    candidate_decision_ref,
)
from intergrax.contracts.decision_verification import (
    VerificationStageKind,
    VerificationStageOutcome,
    VerificationStageRecord,
    validate_verification_finding_code,
    validate_verification_requirement_code,
    validate_verification_stage_kind,
    verification_challenge,
    verification_finding,
    verification_stage_record,
)
from intergrax.contracts.decision_verification_stage import (
    VerificationStageExecutionClass,
    VerificationStageUnavailableError,
)

T = TypeVar("T")

RECEIPT_VERIFICATION_STAGE_KIND = validate_verification_stage_kind("receipt")


@dataclass(frozen=True, slots=True)
class CitedReceipt:
    reference: str
    digest: str


class CitedReceiptProvider(Protocol[T]):
    def extract(self, candidate: CandidateDecision[T]) -> Sequence[CitedReceipt]: ...


class ReceiptDigestResolver(Protocol):
    """Reads the authoritative record; ``None`` when the reference is not of this boundary."""

    def is_available(self) -> bool: ...

    def digest_of(
        self,
        reference: str,
        *,
        tenant_id: str,
        execution: DecisionExecutionLineage,
    ) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ReceiptVerificationStage[T]:
    """Every cited reference must resolve and carry the recorded digest."""

    receipts: CitedReceiptProvider[T]
    resolver: ReceiptDigestResolver
    require_receipts: bool = True

    @property
    def kind(self) -> VerificationStageKind:
        return RECEIPT_VERIFICATION_STAGE_KIND

    @property
    def execution_class(self) -> VerificationStageExecutionClass:
        return VerificationStageExecutionClass.DETERMINISTIC

    async def verify(self, candidate: CandidateDecision[T]) -> VerificationStageRecord:
        if not self.resolver.is_available():
            raise VerificationStageUnavailableError("receipt resolver infrastructure is unavailable")
        cited = tuple(self.receipts.extract(candidate))
        if not cited and self.require_receipts:
            return _refused(candidate, "missing", "artifact cites no receipt")
        identity = candidate.identity
        for receipt in cited:
            digest = self.resolver.digest_of(
                receipt.reference,
                tenant_id=identity.tenant_id,
                execution=identity.execution,
            )
            if digest is None:
                return _refused(candidate, "unresolved", f"receipt does not resolve: {receipt.reference[:120]}")
            if not receipt.digest or digest != receipt.digest:
                return _refused(candidate, "digest_mismatch", f"receipt digest differs: {receipt.reference[:120]}")
        return verification_stage_record(
            proposal_ref=candidate_decision_ref(candidate),
            stage=RECEIPT_VERIFICATION_STAGE_KIND,
            outcome=VerificationStageOutcome.PASSED,
        )


def _refused[T](candidate: CandidateDecision[T], reason: str, message: str) -> VerificationStageRecord:
    proposal_ref = candidate_decision_ref(candidate)
    code = f"verification.receipt.{reason}"
    return verification_stage_record(
        proposal_ref=proposal_ref,
        stage=RECEIPT_VERIFICATION_STAGE_KIND,
        outcome=VerificationStageOutcome.CHALLENGED,
        challenge=verification_challenge(
            proposal_ref=proposal_ref,
            stage=RECEIPT_VERIFICATION_STAGE_KIND,
            requirement_code=validate_verification_requirement_code(code),
            finding=verification_finding(
                code=validate_verification_finding_code(code),
                message=message,
            ),
        ),
    )
