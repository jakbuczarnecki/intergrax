# © Artur Czarnecki. All rights reserved.

"""Blinded pairwise comparison of two arms through the existing assessor path (AHE-W3-02).

The comparator is the host-injected ``RubricAssessorPort`` (no second judge). It receives
one ``BlindedSubmission`` at a time, so arm identity and configuration never reach it. The
pair is judged in both presentation orders (position swap). A verdict is a win only when
every order picks the same label. Orders that disagree are reported as uncertainty, and an
assessor outage (exception, no answer, invalid scores) in any order is an abstention: no
winner, no default, and no agreement or uncertainty figure, because none was measured.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.evaluation_contracts import EvalContractError
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    Rubric,
    RubricAssessorPort,
    score_submission,
)

_TIE_EPSILON = 1e-9


class PairwiseOutcome(StrEnum):
    WIN = "win"
    TIE = "tie"
    UNCERTAIN = "uncertain"
    ABSTAINED = "abstained"


class PairwiseOrderResult(BaseModel):
    """One presentation order: who was shown first, and what the assessor concluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_label: str
    second_label: str
    winner_label: str | None = None
    tie: bool = False
    abstention_reason: str | None = None


class PairwiseVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    advisory: bool = True
    outcome: PairwiseOutcome
    winner_label: str | None = None
    # Share of order results that agree with the most common conclusion; None when unmeasured.
    agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    # 1 - agreement: how much the conclusion depends on presentation order; None when unmeasured.
    uncertainty: float | None = Field(default=None, ge=0.0, le=1.0)
    orders: tuple[PairwiseOrderResult, ...]
    abstention_reason: str | None = None


def _judge_order(
    port: RubricAssessorPort,
    rubric: Rubric,
    first: BlindedSubmission,
    second: BlindedSubmission,
) -> PairwiseOrderResult:
    labels = (first.label, second.label)
    a = score_submission(port, rubric, first)
    b = score_submission(port, rubric, second)
    if a.score is None or b.score is None:
        reason = a.abstention_reason or b.abstention_reason or "assessor_abstained"
        return PairwiseOrderResult(first_label=labels[0], second_label=labels[1], abstention_reason=reason)
    if abs(a.score - b.score) <= _TIE_EPSILON:
        return PairwiseOrderResult(first_label=labels[0], second_label=labels[1], tie=True)
    return PairwiseOrderResult(
        first_label=labels[0],
        second_label=labels[1],
        winner_label=first.label if a.score > b.score else second.label,
    )


def compare_blinded_pair(
    *,
    port: RubricAssessorPort,
    rubric: Rubric,
    left: BlindedSubmission,
    right: BlindedSubmission,
) -> PairwiseVerdict:
    """Judge two blinded submissions in both orders and report agreement and uncertainty."""
    if left.tenant_id != right.tenant_id:
        raise EvalContractError("pairwise comparison needs one tenant")
    if left.label == right.label:
        raise EvalContractError("pairwise comparison needs two distinct labels")
    ordered = sorted((left, right), key=lambda item: item.label)
    orders = (
        _judge_order(port, rubric, ordered[0], ordered[1]),
        _judge_order(port, rubric, ordered[1], ordered[0]),
    )
    failed = [item.abstention_reason for item in orders if item.abstention_reason is not None]
    if failed:
        return PairwiseVerdict(outcome=PairwiseOutcome.ABSTAINED, orders=orders, abstention_reason=failed[0])
    conclusions = [None if item.tie else item.winner_label for item in orders]
    top = max(set(conclusions), key=conclusions.count)
    agreement = conclusions.count(top) / len(conclusions)
    uncertainty = 1.0 - agreement
    if agreement < 1.0:
        return PairwiseVerdict(
            outcome=PairwiseOutcome.UNCERTAIN, agreement=agreement, uncertainty=uncertainty, orders=orders
        )
    outcome = PairwiseOutcome.TIE if top is None else PairwiseOutcome.WIN
    return PairwiseVerdict(
        outcome=outcome, winner_label=top, agreement=agreement, uncertainty=uncertainty, orders=orders
    )
