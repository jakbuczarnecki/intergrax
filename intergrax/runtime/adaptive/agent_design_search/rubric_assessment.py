# © Artur Czarnecki. All rights reserved.

"""Rubric-based advisory assessment of open-ended work, behind a port (AHE-W3-03).

This module calls no model provider: the host injects a ``RubricAssessorPort``. A score
is advisory, is given to one blinded submission at a time and is discarded entirely when
the assessor's scores depend on presentation order.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluation_contracts import EvalRevisionRef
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
    criteria: tuple[RubricCriterion, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Rubric:
        if len({item.criterion_id for item in self.criteria}) != len(self.criteria):
            raise ValueError("rubric criterion ids must be unique")
        return self


class RubricScores(BaseModel):
    """Assessor answer for one submission: a score in [0, 1] per rubric criterion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scores: dict[str, float]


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
    abstention_reason: str | None = None


class RubricReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    advisory: Literal[True] = True
    status: RubricReportStatus
    assessor: EvalRevisionRef
    rubric_id: str
    rubric_revision: str
    scores: tuple[RubricLabelScore, ...] = ()

    def score(self, label: str) -> float | None:
        if self.status is not RubricReportStatus.USABLE:
            return None
        return next((item.score for item in self.scores if item.label == label), None)


def score_submission(port: RubricAssessorPort, rubric: Rubric, submission: BlindedSubmission) -> RubricLabelScore:
    def abstain(reason: str) -> RubricLabelScore:
        return RubricLabelScore(label=submission.label, score=None, abstention_reason=reason)

    try:
        answer = port.assess(rubric, submission)
    except Exception as exc:  # noqa: BLE001 - an assessor failure is an abstention, never a verdict
        return abstain(f"assessor_failed:{type(exc).__name__}")
    if answer is None:
        return abstain("assessor_abstained")
    expected = {item.criterion_id for item in rubric.criteria}
    if set(answer.scores) != expected or not all(0.0 <= value <= 1.0 for value in answer.scores.values()):
        return abstain("invalid_scores")
    weight = sum(item.weight for item in rubric.criteria)
    score = sum(item.weight * answer.scores[item.criterion_id] for item in rubric.criteria) / weight
    return RubricLabelScore(label=submission.label, score=score)


def assess_with_rubric(
    *,
    port: RubricAssessorPort,
    rubric: Rubric,
    submissions: tuple[BlindedSubmission, ...],
) -> RubricReport:
    """Score every submission twice, in label order and reversed."""
    ordered = sorted(submissions, key=lambda item: item.label)
    forward = {item.label: score_submission(port, rubric, item) for item in ordered}
    backward = {item.label: score_submission(port, rubric, item) for item in reversed(ordered)}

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
        scores=tuple(forward.values()),
    )
