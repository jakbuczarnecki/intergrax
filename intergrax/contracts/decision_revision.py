# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Decision revision policy contracts (DS-REV-01).

Canonical Decision-owned semantics for reacting to Verification challenges.
Revision authorization is distinct from verification, execution retry, and HITL.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from intergrax.contracts.decision_record import (
    DecisionProposalRef,
    decision_proposal_ref_sort_key,
)
from intergrax.contracts.decision_verification import (
    VerificationDisposition,
    VerificationResult,
)


class DecisionRevisionDisposition(StrEnum):
    """Semantic revision eligibility for one challenged proposal."""

    ALLOWED = "allowed"
    NOT_REQUIRED = "not_required"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True, slots=True)
class DecisionRevisionPolicy:
    """Immutable revision budget configuration."""

    max_revisions: int

    def __post_init__(self) -> None:
        if type(self.max_revisions) is not int or isinstance(self.max_revisions, bool):
            raise TypeError("DecisionRevisionPolicy.max_revisions must be int")
        if self.max_revisions < 0:
            raise ValueError("DecisionRevisionPolicy.max_revisions must be >= 0")


def decision_revision_policy(*, max_revisions: int) -> DecisionRevisionPolicy:
    """Build one revision policy with explicit non-negative budget."""
    return DecisionRevisionPolicy(max_revisions=max_revisions)


class DecisionRevisionStateMismatchError(ValueError):
    """Raised when revision state does not match the verification proposal."""


class DecisionRevisionPolicyMismatchError(ValueError):
    """Raised when resume policy disagrees with checkpointed revision budget."""


@dataclass(frozen=True, slots=True)
class DecisionRevisionCheckpointState:
    """Immutable durable snapshot of revision budget bound to one exact proposal."""

    proposal_ref: DecisionProposalRef
    revision_count: int
    max_revisions: int

    def __post_init__(self) -> None:
        if type(self.proposal_ref) is not DecisionProposalRef:
            raise TypeError(
                "DecisionRevisionCheckpointState.proposal_ref must be DecisionProposalRef",
            )
        if type(self.revision_count) is not int or isinstance(self.revision_count, bool):
            raise TypeError(
                "DecisionRevisionCheckpointState.revision_count must be int",
            )
        if type(self.max_revisions) is not int or isinstance(self.max_revisions, bool):
            raise TypeError(
                "DecisionRevisionCheckpointState.max_revisions must be int",
            )
        if self.revision_count < 0:
            raise ValueError(
                "DecisionRevisionCheckpointState.revision_count must be >= 0",
            )
        if self.max_revisions < 0:
            raise ValueError(
                "DecisionRevisionCheckpointState.max_revisions must be >= 0",
            )
        if self.revision_count > self.max_revisions:
            raise ValueError(
                "DecisionRevisionCheckpointState.revision_count must be <= max_revisions",
            )


def decision_revision_checkpoint_state(
    *,
    proposal_ref: DecisionProposalRef,
    revision_count: int,
    max_revisions: int,
) -> DecisionRevisionCheckpointState:
    """Capture one validated revision checkpoint snapshot."""
    if type(proposal_ref) is not DecisionProposalRef:
        raise TypeError("proposal_ref must be DecisionProposalRef")
    return DecisionRevisionCheckpointState(
        proposal_ref=proposal_ref,
        revision_count=revision_count,
        max_revisions=max_revisions,
    )


def revision_state_from_checkpoint(
    checkpoint: DecisionRevisionCheckpointState,
) -> DecisionRevisionState:
    """Restore runtime revision state from one durable checkpoint snapshot."""
    if type(checkpoint) is not DecisionRevisionCheckpointState:
        raise TypeError("checkpoint must be DecisionRevisionCheckpointState")
    return DecisionRevisionState(
        proposal_ref=checkpoint.proposal_ref,
        revision_count=checkpoint.revision_count,
    )


def revision_policy_from_checkpoint(
    checkpoint: DecisionRevisionCheckpointState,
) -> DecisionRevisionPolicy:
    """Restore authoritative revision policy from one durable checkpoint snapshot."""
    if type(checkpoint) is not DecisionRevisionCheckpointState:
        raise TypeError("checkpoint must be DecisionRevisionCheckpointState")
    return decision_revision_policy(max_revisions=checkpoint.max_revisions)


def validate_resume_revision_policy(
    *,
    checkpoint_revision: DecisionRevisionCheckpointState,
    runtime_policy: DecisionRevisionPolicy,
) -> None:
    """Fail closed when runtime policy would reset a checkpointed revision ceiling."""
    if type(checkpoint_revision) is not DecisionRevisionCheckpointState:
        raise TypeError("checkpoint_revision must be DecisionRevisionCheckpointState")
    if type(runtime_policy) is not DecisionRevisionPolicy:
        raise TypeError("runtime_policy must be DecisionRevisionPolicy")
    if runtime_policy.max_revisions != checkpoint_revision.max_revisions:
        raise DecisionRevisionPolicyMismatchError(
            "resume revision policy max_revisions must match checkpoint policy",
        )


@dataclass(frozen=True, slots=True)
class DecisionRevisionState:
    """Current semantic revision progress bound to one exact proposal."""

    proposal_ref: DecisionProposalRef
    revision_count: int

    def __post_init__(self) -> None:
        if type(self.proposal_ref) is not DecisionProposalRef:
            raise TypeError("DecisionRevisionState.proposal_ref must be DecisionProposalRef")
        if type(self.revision_count) is not int or isinstance(self.revision_count, bool):
            raise TypeError("DecisionRevisionState.revision_count must be int")
        if self.revision_count < 0:
            raise ValueError("DecisionRevisionState.revision_count must be >= 0")


def initial_decision_revision_state(
    proposal_ref: DecisionProposalRef,
) -> DecisionRevisionState:
    """Return revision state for an initial candidate (revision_count = 0)."""
    if type(proposal_ref) is not DecisionProposalRef:
        raise TypeError("proposal_ref must be DecisionProposalRef")
    return DecisionRevisionState(proposal_ref=proposal_ref, revision_count=0)


@dataclass(frozen=True, slots=True)
class DecisionRevisionDecision:
    """Revision eligibility outcome bound to one exact challenged proposal."""

    disposition: DecisionRevisionDisposition
    proposal_ref: DecisionProposalRef
    policy: DecisionRevisionPolicy
    revision_number: int | None = None

    def __post_init__(self) -> None:
        if type(self.disposition) is not DecisionRevisionDisposition:
            raise TypeError(
                "DecisionRevisionDecision.disposition must be DecisionRevisionDisposition",
            )
        if type(self.proposal_ref) is not DecisionProposalRef:
            raise TypeError(
                "DecisionRevisionDecision.proposal_ref must be DecisionProposalRef",
            )
        if type(self.policy) is not DecisionRevisionPolicy:
            raise TypeError(
                "DecisionRevisionDecision.policy must be DecisionRevisionPolicy",
            )
        if self.revision_number is not None:
            if type(self.revision_number) is not int or isinstance(
                self.revision_number,
                bool,
            ):
                raise TypeError("DecisionRevisionDecision.revision_number must be int")
            if self.revision_number < 1:
                raise ValueError(
                    "DecisionRevisionDecision.revision_number must be >= 1 when set",
                )
        if self.disposition is DecisionRevisionDisposition.ALLOWED:
            if self.revision_number is None:
                raise ValueError(
                    "DecisionRevisionDecision.revision_number is required when ALLOWED",
                )
        elif self.revision_number is not None:
            raise ValueError(
                "DecisionRevisionDecision.revision_number must be None unless ALLOWED",
            )


@dataclass(frozen=True, slots=True)
class DecisionRevisionAuthorization:
    """Immutable authorization to mint one semantic revision for one proposal."""

    proposal_ref: DecisionProposalRef
    policy: DecisionRevisionPolicy
    revision_number: int

    def __post_init__(self) -> None:
        if type(self.proposal_ref) is not DecisionProposalRef:
            raise TypeError(
                "DecisionRevisionAuthorization.proposal_ref must be DecisionProposalRef",
            )
        if type(self.policy) is not DecisionRevisionPolicy:
            raise TypeError(
                "DecisionRevisionAuthorization.policy must be DecisionRevisionPolicy",
            )
        if type(self.revision_number) is not int or isinstance(self.revision_number, bool):
            raise TypeError(
                "DecisionRevisionAuthorization.revision_number must be int",
            )
        if self.revision_number < 1:
            raise ValueError(
                "DecisionRevisionAuthorization.revision_number must be >= 1",
            )
        if self.revision_number > self.policy.max_revisions:
            raise ValueError(
                "DecisionRevisionAuthorization.revision_number exceeds policy.max_revisions",
            )


def _proposal_ref_key(ref: DecisionProposalRef) -> tuple[str | int | None, ...]:
    return decision_proposal_ref_sort_key(ref)


def proposal_refs_match(
    left: DecisionProposalRef,
    right: DecisionProposalRef,
) -> bool:
    """Return whether two proposal references denote the same exact version."""
    return _proposal_ref_key(left) == _proposal_ref_key(right)


@runtime_checkable
class DecisionRevisionPolicyEvaluator(Protocol):
    """Optional substitution seam for custom revision policy behavior."""

    def evaluate(
        self,
        *,
        policy: DecisionRevisionPolicy,
        state: DecisionRevisionState,
        verification_result: VerificationResult,
    ) -> DecisionRevisionDecision:
        """Evaluate revision eligibility for one verification result."""
        ...


@dataclass(frozen=True, slots=True)
class _ExpectedRevisionSemantics:
    """Canonical disposition and revision_number for one policy evaluation."""

    disposition: DecisionRevisionDisposition
    revision_number: int | None


def _canonical_revision_semantics(
    *,
    policy: DecisionRevisionPolicy,
    state: DecisionRevisionState,
    verification_result: VerificationResult,
) -> _ExpectedRevisionSemantics:
    """Derive the single canonical revision semantics for policy + state + result."""
    if not proposal_refs_match(state.proposal_ref, verification_result.proposal_ref):
        raise DecisionRevisionStateMismatchError(
            "revision state proposal_ref must match verification_result proposal_ref",
        )
    if verification_result.disposition is VerificationDisposition.PASSED:
        return _ExpectedRevisionSemantics(
            disposition=DecisionRevisionDisposition.NOT_REQUIRED,
            revision_number=None,
        )
    if verification_result.disposition is not VerificationDisposition.CHALLENGED:
        raise ValueError(
            "verification_result.disposition must be PASSED or CHALLENGED",
        )
    if state.revision_count < policy.max_revisions:
        return _ExpectedRevisionSemantics(
            disposition=DecisionRevisionDisposition.ALLOWED,
            revision_number=state.revision_count + 1,
        )
    return _ExpectedRevisionSemantics(
        disposition=DecisionRevisionDisposition.EXHAUSTED,
        revision_number=None,
    )


def validate_revision_decision_against_inputs(
    *,
    policy: DecisionRevisionPolicy,
    state: DecisionRevisionState,
    verification_result: VerificationResult,
    revision_decision: DecisionRevisionDecision,
) -> None:
    """Reject custom evaluator output that violates canonical revision invariants."""
    if type(policy) is not DecisionRevisionPolicy:
        raise TypeError("policy must be DecisionRevisionPolicy")
    if type(state) is not DecisionRevisionState:
        raise TypeError("state must be DecisionRevisionState")
    if type(verification_result) is not VerificationResult:
        raise TypeError("verification_result must be VerificationResult")
    if type(revision_decision) is not DecisionRevisionDecision:
        raise TypeError("revision_decision must be DecisionRevisionDecision")
    if revision_decision.policy != policy:
        raise ValueError("revision_decision.policy must match evaluation policy")
    if not proposal_refs_match(state.proposal_ref, verification_result.proposal_ref):
        raise DecisionRevisionStateMismatchError(
            "revision state proposal_ref must match verification_result proposal_ref",
        )
    if not proposal_refs_match(
        revision_decision.proposal_ref,
        verification_result.proposal_ref,
    ):
        raise ValueError(
            "revision_decision.proposal_ref must match verification_result proposal_ref",
        )
    expected = _canonical_revision_semantics(
        policy=policy,
        state=state,
        verification_result=verification_result,
    )
    if revision_decision.disposition is not expected.disposition:
        raise ValueError(
            "revision_decision.disposition must match canonical expected disposition",
        )
    if revision_decision.revision_number != expected.revision_number:
        raise ValueError(
            "revision_decision.revision_number must match canonical expected revision_number",
        )


def evaluate_decision_revision(
    *,
    policy: DecisionRevisionPolicy,
    state: DecisionRevisionState,
    verification_result: VerificationResult,
) -> DecisionRevisionDecision:
    """Canonical revision policy evaluation for one verification result."""
    if type(policy) is not DecisionRevisionPolicy:
        raise TypeError("policy must be DecisionRevisionPolicy")
    if type(state) is not DecisionRevisionState:
        raise TypeError("state must be DecisionRevisionState")
    if type(verification_result) is not VerificationResult:
        raise TypeError("verification_result must be VerificationResult")
    expected = _canonical_revision_semantics(
        policy=policy,
        state=state,
        verification_result=verification_result,
    )
    return DecisionRevisionDecision(
        disposition=expected.disposition,
        proposal_ref=verification_result.proposal_ref,
        policy=policy,
        revision_number=expected.revision_number,
    )


def evaluate_decision_revision_with(
    *,
    evaluator: DecisionRevisionPolicyEvaluator,
    policy: DecisionRevisionPolicy,
    state: DecisionRevisionState,
    verification_result: VerificationResult,
) -> DecisionRevisionDecision:
    """Evaluate via a custom evaluator and reject semantically invalid output."""
    if type(policy) is not DecisionRevisionPolicy:
        raise TypeError("policy must be DecisionRevisionPolicy")
    if type(state) is not DecisionRevisionState:
        raise TypeError("state must be DecisionRevisionState")
    if type(verification_result) is not VerificationResult:
        raise TypeError("verification_result must be VerificationResult")
    decision = evaluator.evaluate(
        policy=policy,
        state=state,
        verification_result=verification_result,
    )
    validate_revision_decision_against_inputs(
        policy=policy,
        state=state,
        verification_result=verification_result,
        revision_decision=decision,
    )
    return decision


def decision_revision_authorization(
    *,
    revision_decision: DecisionRevisionDecision,
) -> DecisionRevisionAuthorization:
    """Mint one revision authorization from an ALLOWED revision decision."""
    if type(revision_decision) is not DecisionRevisionDecision:
        raise TypeError("revision_decision must be DecisionRevisionDecision")
    if revision_decision.disposition is not DecisionRevisionDisposition.ALLOWED:
        raise ValueError(
            "revision authorization requires DecisionRevisionDisposition.ALLOWED",
        )
    if revision_decision.revision_number is None:
        raise ValueError("revision authorization requires revision_number")
    return DecisionRevisionAuthorization(
        proposal_ref=revision_decision.proposal_ref,
        policy=revision_decision.policy,
        revision_number=revision_decision.revision_number,
    )


DECISION_REVISION_BRIEF_METADATA_KEY = "decision_revision.v1"
"""Runtime request metadata key carrying the brief to a revising producer."""


@dataclass(frozen=True, slots=True)
class DecisionRevisionChallengeBrief:
    """One verification challenge the revised Decision Version must answer."""

    stage: str
    requirement_code: str
    finding_code: str
    message: str

    def __post_init__(self) -> None:
        for name, value in (
            ("stage", self.stage),
            ("requirement_code", self.requirement_code),
            ("finding_code", self.finding_code),
            ("message", self.message),
        ):
            if type(value) is not str:
                raise TypeError(f"DecisionRevisionChallengeBrief.{name} must be str")

    def to_metadata(self) -> dict[str, str]:
        return {
            "stage": self.stage,
            "requirement_code": self.requirement_code,
            "finding_code": self.finding_code,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class DecisionRevisionBrief:
    """What a producer is told when the host re-runs it for a revision."""

    decision_id: str
    challenged_version: int
    branch_id: str
    revision_number: int
    challenges: tuple[DecisionRevisionChallengeBrief, ...]

    def __post_init__(self) -> None:
        if type(self.decision_id) is not str or not self.decision_id:
            raise ValueError("DecisionRevisionBrief.decision_id must be a non-empty str")
        if type(self.branch_id) is not str or not self.branch_id:
            raise ValueError("DecisionRevisionBrief.branch_id must be a non-empty str")
        if type(self.challenged_version) is not int or self.challenged_version < 1:
            raise ValueError("DecisionRevisionBrief.challenged_version must be int >= 1")
        if type(self.revision_number) is not int or self.revision_number < 1:
            raise ValueError("DecisionRevisionBrief.revision_number must be int >= 1")
        if type(self.challenges) is not tuple or not all(
            type(item) is DecisionRevisionChallengeBrief for item in self.challenges
        ):
            raise TypeError("DecisionRevisionBrief.challenges must be a tuple of challenge briefs")

    def to_metadata(self) -> dict[str, object]:
        """JSON-safe form placed under DECISION_REVISION_BRIEF_METADATA_KEY."""
        return {
            "decision_id": self.decision_id,
            "challenged_version": self.challenged_version,
            "branch_id": self.branch_id,
            "revision_number": self.revision_number,
            "challenges": [item.to_metadata() for item in self.challenges],
        }


def decision_revision_brief_from_metadata(
    metadata: Mapping[str, object],
) -> DecisionRevisionBrief | None:
    """Read the revision brief from request metadata; None outside a revision."""
    raw = metadata.get(DECISION_REVISION_BRIEF_METADATA_KEY)
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("decision revision brief metadata must be a mapping")
    challenges = raw["challenges"]
    if not isinstance(challenges, list | tuple):
        raise TypeError("decision revision brief challenges must be a list")
    return DecisionRevisionBrief(
        decision_id=raw["decision_id"],
        challenged_version=raw["challenged_version"],
        branch_id=raw["branch_id"],
        revision_number=raw["revision_number"],
        challenges=tuple(
            DecisionRevisionChallengeBrief(
                stage=item["stage"],
                requirement_code=item["requirement_code"],
                finding_code=item["finding_code"],
                message=item["message"],
            )
            for item in challenges
        ),
    )


def decision_revision_brief(
    *,
    decision_id: str,
    challenged_version: int,
    branch_id: str,
    authorization: DecisionRevisionAuthorization,
    verification_result: VerificationResult,
) -> DecisionRevisionBrief:
    """Build the brief from the challenges of one verification result."""
    return DecisionRevisionBrief(
        decision_id=decision_id,
        challenged_version=challenged_version,
        branch_id=branch_id,
        revision_number=authorization.revision_number,
        challenges=tuple(
            DecisionRevisionChallengeBrief(
                stage=str(record.challenge.stage),
                requirement_code=str(record.challenge.requirement_code),
                finding_code=str(record.challenge.finding.code),
                message=record.challenge.finding.message,
            )
            for record in verification_result.stage_records
            if record.challenge is not None
        ),
    )
