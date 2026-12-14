# © Artur Czarnecki. All rights reserved.

"""Rubric-based advisory assessment of open-ended work, behind a port (AHE-W3-03).

This module calls no model provider: the host injects a ``RubricAssessorPort``. A score
is advisory, is given to one blinded submission at a time and is discarded entirely when
the assessor's scores depend on presentation order.
"""

from __future__ import annotations

import math
import re
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import EvalContractError, EvalRevisionRef
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission

_ORDER_EPSILON = 1e-9


class RubricCriterion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    criterion_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)


class Rubric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rubric_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    # The objective this rubric was written for; a rubric never assesses another objective.
    objective_id: str = Field(min_length=1)
    criteria: tuple[RubricCriterion, ...] = Field(min_length=1)

    @property
    def digest(self) -> str:
        """Content identity: a criterion edit without a new revision still changes it."""
        return stable_payload_hash(self.model_dump(mode="json"))

    @model_validator(mode="after")
    def _unique(self) -> Rubric:
        if len({item.criterion_id for item in self.criteria}) != len(self.criteria):
            raise ValueError("rubric criterion ids must be unique")
        return self


class RubricScores(BaseModel):
    """Assessor answer for one submission: a score in [0, 1] per rubric criterion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scores: dict[str, float]
    # How far the assessor stands behind the scores, in [0, 1]; there is no default.
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    # False: the confidence is a declared constant, not a measurement of this answer.
    confidence_measured: bool = True


@runtime_checkable
class RubricAssessorPort(Protocol):
    @property
    def assessor(self) -> EvalRevisionRef: ...

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        """Score one blinded submission, or return ``None`` to abstain."""
        ...


class RubricReportStatus(StrEnum):
    USABLE = "usable"
    ORDER_SENSITIVE = "order_sensitive"
    NOT_INDEPENDENT = "not_independent"


class RubricLabelScore(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    score: float | None
    confidence: float | None = None
    confidence_measured: bool = True
    abstention_reason: str | None = None


class RubricReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    advisory: Literal[True] = True
    status: RubricReportStatus
    assessor: EvalRevisionRef
    rubric_id: str
    rubric_revision: str
    objective_id: str
    rubric_digest: str
    scores: tuple[RubricLabelScore, ...] = ()

    @property
    def identity(self) -> tuple[str, str, str, str]:
        return (self.objective_id, self.rubric_id, self.rubric_revision, self.rubric_digest)

    @property
    def confidence(self) -> float | None:
        """The weakest confidence; unknown unless the report is usable and every label was scored."""
        if self.status is not RubricReportStatus.USABLE or not self.scores:
            return None
        known = [item.confidence for item in self.scores if item.score is not None and item.confidence is not None]
        return min(known) if len(known) == len(self.scores) else None

    @property
    def confidence_measured(self) -> bool:
        """True only when a confidence is reported and every scored label's confidence was measured."""
        return self.confidence is not None and all(item.confidence_measured for item in self.scores)

    def score(self, label: str) -> float | None:
        if self.status is not RubricReportStatus.USABLE:
            return None
        return next((item.score for item in self.scores if item.label == label), None)


def _score_one(port: RubricAssessorPort, rubric: Rubric, submission: BlindedSubmission) -> RubricLabelScore:
    def abstain(reason: str) -> RubricLabelScore:
        return RubricLabelScore(label=submission.label, score=None, abstention_reason=reason)

    try:
        answer = port.assess(rubric, submission)
    except Exception as exc:  # noqa: BLE001 - an assessor failure is an abstention, never a verdict
        return abstain(f"assessor_failed:{type(exc).__name__}")
    if answer is None:
        return abstain("assessor_abstained")
    expected = {item.criterion_id for item in rubric.criteria}
    if set(answer.scores) != expected or not all(
        math.isfinite(value) and 0.0 <= value <= 1.0 for value in answer.scores.values()
    ):
        return abstain("invalid_scores")
    weight = sum(item.weight for item in rubric.criteria)
    score = sum(item.weight * answer.scores[item.criterion_id] for item in rubric.criteria) / weight
    return RubricLabelScore(
        label=submission.label,
        score=score,
        confidence=answer.confidence,
        confidence_measured=answer.confidence_measured,
    )


def assess_with_rubric(
    *,
    port: RubricAssessorPort,
    rubric: Rubric,
    submissions: tuple[BlindedSubmission, ...],
) -> RubricReport:
    """Score every submission twice, in label order and reversed."""
    ordered = sorted(submissions, key=lambda item: item.label)
    forward = {item.label: _score_one(port, rubric, item) for item in ordered}
    backward = {item.label: _score_one(port, rubric, item) for item in reversed(ordered)}

    def moved(label: str) -> bool:
        first, second = forward[label].score, backward[label].score
        if first is None or second is None:
            return first is not second
        return abs(first - second) > _ORDER_EPSILON

    sensitive = any(moved(label) for label in forward)
    return RubricReport(
        status=RubricReportStatus.ORDER_SENSITIVE if sensitive else RubricReportStatus.USABLE,
        assessor=port.assessor,
        rubric_id=rubric.rubric_id,
        rubric_revision=rubric.revision,
        objective_id=rubric.objective_id,
        rubric_digest=rubric.digest,
        scores=tuple(forward.values()),
    )


def ensure_comparable(identities: tuple[tuple[str, str, str, str], ...]) -> None:
    """Assessments under different rubric versions are not comparable and are never mixed."""
    if len(set(identities)) > 1:
        raise EvalContractError("rubric assessments of different rubric versions are not comparable")


LAB_ASSESSOR_CONFIDENCE = 0.5
_WORD = re.compile(r"[a-z0-9]+")


class LabRubricAssessor:
    """Deterministic LAB assessor: criterion score = share of its description words in the output.

    It makes no model call and needs no spend authorization (OQ-18), so it consumes no model
    usage and reports none. Its confidence is a fixed, low constant: keyword coverage is a
    weak proxy and must never read as a strong verdict.
    """

    def __init__(self, assessor: EvalRevisionRef | None = None) -> None:
        self.assessor = assessor or EvalRevisionRef(ref_id="lab-rubric-assessor", revision="1")

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        words = set(_WORD.findall(" ".join(item.output_text for item in submission.items).lower()))
        scores: dict[str, float] = {}
        for criterion in rubric.criteria:
            wanted = set(_WORD.findall(criterion.description.lower()))
            scores[criterion.criterion_id] = len(wanted & words) / len(wanted) if wanted else 0.0
        return RubricScores(scores=scores, confidence=LAB_ASSESSOR_CONFIDENCE, confidence_measured=False)
