# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Producer/evaluator independence for semantic verification (IIS-W6-07).

Identities are host declarations, not observations of the served model. An identity
that is not known is never treated as different from another one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, TypeVar

from intergrax.contracts.decision_disagreement import UnresolvedQuestion
from intergrax.contracts.decision_record import (
    CandidateDecision,
    DecisionProposalRef,
)
from intergrax.contracts.semantic_verification import SemanticJudge
from intergrax.llm_adapters.contracts.llm_adapter import LLMAdapter
from intergrax.llm_adapters.contracts.llm_provider import llm_provider_slug

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class EvaluatorIdentity:
    """Identity of one producer or evaluator; ``None`` means unknown."""

    agent_id: str | None = None
    profile_id: str | None = None
    provider: str | None = None
    model: str | None = None

    def describe(self) -> str:
        return (
            f"agent={self.agent_id or 'unknown'} profile={self.profile_id or 'unknown'} "
            f"provider={self.provider or 'unknown'} model={self.model or 'unknown'}"
        )


def adapter_identity(
    adapter: LLMAdapter,
    *,
    agent_id: str | None,
    profile_id: str | None,
) -> EvaluatorIdentity:
    """Identity as declared by one LLM adapter; blank values stay unknown."""

    provider = adapter.provider
    model = adapter.model
    return EvaluatorIdentity(
        agent_id=_known(agent_id),
        profile_id=_known(profile_id),
        provider=llm_provider_slug(provider) if provider else None,
        model=_known(model),
    )


def _known(value: str | None) -> str | None:
    if value is None or not value.strip():
        return None
    return value.strip()


class IndependenceRefusal(StrEnum):
    UNKNOWN_PRODUCER_IDENTITY = "unknown_producer_identity"
    UNKNOWN_EVALUATOR_IDENTITY = "unknown_evaluator_identity"
    SAME_AGENT = "same_agent"
    SAME_PROFILE = "same_profile"
    SAME_MODEL = "same_model"


@dataclass(frozen=True, slots=True)
class IndependenceAssessment:
    """Both identities and every reason independence is not shown."""

    producer: EvaluatorIdentity
    evaluator: EvaluatorIdentity
    refusals: tuple[IndependenceRefusal, ...]

    @property
    def independent(self) -> bool:
        return not self.refusals


def assess_independence(
    producer: EvaluatorIdentity,
    evaluator: EvaluatorIdentity,
) -> IndependenceAssessment:
    """Agent, profile and model must each be known on both sides and differ.

    The same model name through another provider is not independent. The provider must be
    known, but need not differ.
    """

    refusals: list[IndependenceRefusal] = []
    if not _complete(producer):
        refusals.append(IndependenceRefusal.UNKNOWN_PRODUCER_IDENTITY)
    if not _complete(evaluator):
        refusals.append(IndependenceRefusal.UNKNOWN_EVALUATOR_IDENTITY)
    for mine, theirs, reason in (
        (producer.agent_id, evaluator.agent_id, IndependenceRefusal.SAME_AGENT),
        (producer.profile_id, evaluator.profile_id, IndependenceRefusal.SAME_PROFILE),
        (producer.model, evaluator.model, IndependenceRefusal.SAME_MODEL),
    ):
        if mine and theirs and mine.strip().casefold() == theirs.strip().casefold():
            refusals.append(reason)
    return IndependenceAssessment(producer, evaluator, tuple(refusals))


def _complete(identity: EvaluatorIdentity) -> bool:
    return all(
        _known(value) is not None
        for value in (identity.agent_id, identity.profile_id, identity.provider, identity.model)
    )


class ProducerIdentityProvider(Protocol[T]):
    def resolve(self, candidate: CandidateDecision[T]) -> EvaluatorIdentity: ...


@dataclass(frozen=True, slots=True)
class SemanticEvaluator:
    """One judge together with the identity it is declared to run as."""

    judge: SemanticJudge
    identity: EvaluatorIdentity


@dataclass(frozen=True, slots=True)
class EvaluatorVerdict:
    identity: EvaluatorIdentity
    passed: bool
    score: float
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SemanticEvaluationRecord:
    """What one semantic stage run saw. It grants no authority and is not certification."""

    proposal_ref: DecisionProposalRef
    assessments: tuple[IndependenceAssessment, ...]
    verdicts: tuple[EvaluatorVerdict, ...] = ()
    disagreement: UnresolvedQuestion | None = None


class SemanticEvaluationRecorder(Protocol):
    def record(self, evaluation: SemanticEvaluationRecord) -> None: ...
