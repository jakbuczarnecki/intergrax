# © Artur Czarnecki. All rights reserved.

"""Blinded pairwise comparison of two arms through the existing assessor path (AHE-W3-02).

The comparator is the host-injected assessor port (no second judge): ``PairwiseAssessorPort``
extends ``RubricAssessorPort`` with an optional ``assess_pair`` that receives both blinded
submissions in slot order (first, second). The pair is judged twice with the slots swapped,
so a judge that favours a slot disagrees with itself and the verdict is ``UNCERTAIN``.

An assessor without ``assess_pair`` cannot be position-swapped: the verdict is
``POSITION_SWAP_UNSUPPORTED``, never a win. An assessor outage (exception or no answer) is an
abstention: no winner, no agreement or uncertainty figure, and no further judge call.
Consumption of every call goes to an optional hook; unknown consumption stays ``None``.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluation_contracts import EvalContractError, EvalRevisionRef
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import Rubric, RubricAssessorPort


class PairwisePreference(StrEnum):
    FIRST = "first"
    SECOND = "second"
    TIE = "tie"


class PairwiseAnswer(BaseModel):
    """Assessor answer for one ordered pair, with the consumption it reports (None = unknown)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preference: PairwisePreference
    tokens: int | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


@runtime_checkable
class PairwiseAssessorPort(RubricAssessorPort, Protocol):
    def assess_pair(self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission) -> PairwiseAnswer | None:
        """Judge two blinded submissions presented in slot order, or return ``None`` to abstain."""
        ...


class JudgeCallRecord(BaseModel):
    """One judge call, for accounting. ``tokens`` and ``cost`` are None when not reported."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    assessor: EvalRevisionRef
    order_index: int
    first_label: str
    second_label: str
    answered: bool
    tokens: int | None = None
    cost: float | None = None


JudgeAccountingHook = Callable[[JudgeCallRecord], None]


class PairwiseOutcome(StrEnum):
    WIN = "win"
    TIE = "tie"
    UNCERTAIN = "uncertain"
    ABSTAINED = "abstained"
    POSITION_SWAP_UNSUPPORTED = "position_swap_unsupported"


class PairwiseOrderResult(BaseModel):
    """One presentation order: who was in the first slot, and what the assessor concluded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first_label: str
    second_label: str
    winner_label: str | None = None
    tie: bool = False
    abstention_reason: str | None = None


class PairwiseVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    advisory: Literal[True] = True
    assessor: EvalRevisionRef
    rubric_id: str
    rubric_revision: str
    outcome: PairwiseOutcome
    winner_label: str | None = None
    # Share of order results that agree with the most common conclusion; None when unmeasured.
    agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    # 1 - agreement: how much the conclusion depends on presentation order; None when unmeasured.
    uncertainty: float | None = Field(default=None, ge=0.0, le=1.0)
    orders: tuple[PairwiseOrderResult, ...] = ()
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def _winner_only_for_a_win(self) -> PairwiseVerdict:
        if (self.winner_label is not None) != (self.outcome is PairwiseOutcome.WIN):
            raise ValueError("winner_label is set if and only if the outcome is a win")
        return self


def _judge_order(
    port: PairwiseAssessorPort,
    rubric: Rubric,
    first: BlindedSubmission,
    second: BlindedSubmission,
    *,
    order_index: int,
    hook: JudgeAccountingHook | None,
) -> PairwiseOrderResult:
    answer: PairwiseAnswer | None = None
    reason: str | None = None
    try:
        result: object = port.assess_pair(rubric, first, second)
        if result is not None and not isinstance(result, PairwiseAnswer):
            raise TypeError("assessor answered with an unexpected type")
        answer = result
    except Exception as exc:  # noqa: BLE001 - an assessor failure is an abstention, never a verdict
        reason = f"assessor_failed:{type(exc).__name__}"
    if answer is None and reason is None:
        reason = "assessor_abstained"
    if hook is not None:
        hook(
            JudgeCallRecord(
                assessor=port.assessor,
                order_index=order_index,
                first_label=first.label,
                second_label=second.label,
                answered=answer is not None,
                tokens=None if answer is None else answer.tokens,
                cost=None if answer is None else answer.cost,
            )
        )
    if answer is None:
        return PairwiseOrderResult(first_label=first.label, second_label=second.label, abstention_reason=reason)
    if answer.preference is PairwisePreference.TIE:
        return PairwiseOrderResult(first_label=first.label, second_label=second.label, tie=True)
    winner = first.label if answer.preference is PairwisePreference.FIRST else second.label
    return PairwiseOrderResult(first_label=first.label, second_label=second.label, winner_label=winner)


def compare_blinded_pair(
    *,
    port: RubricAssessorPort,
    rubric: Rubric,
    left: BlindedSubmission,
    right: BlindedSubmission,
    accounting: JudgeAccountingHook | None = None,
) -> PairwiseVerdict:
    """Judge two blinded submissions in both slot orders; report agreement and uncertainty."""
    if left.tenant_id != right.tenant_id:
        raise EvalContractError("pairwise comparison needs one tenant")
    if left.label == right.label:
        raise EvalContractError("pairwise comparison needs two distinct labels")
    if not isinstance(port, PairwiseAssessorPort):
        return PairwiseVerdict(
            assessor=port.assessor,
            rubric_id=rubric.rubric_id,
            rubric_revision=rubric.revision,
            outcome=PairwiseOutcome.POSITION_SWAP_UNSUPPORTED,
            abstention_reason="assessor_has_no_pairwise_method",
        )
    one, two = sorted((left, right), key=lambda item: item.label)
    orders: list[PairwiseOrderResult] = []
    for index, (first, second) in enumerate(((one, two), (two, one))):
        result = _judge_order(port, rubric, first, second, order_index=index, hook=accounting)
        orders.append(result)
        if result.abstention_reason is not None:
            # No further judge call after an outage.
            return PairwiseVerdict(
                assessor=port.assessor,
                rubric_id=rubric.rubric_id,
                rubric_revision=rubric.revision,
                outcome=PairwiseOutcome.ABSTAINED,
                orders=tuple(orders),
                abstention_reason=result.abstention_reason,
            )
    conclusions = [None if item.tie else item.winner_label for item in orders]
    top = max(set(conclusions), key=conclusions.count)
    agreement = conclusions.count(top) / len(conclusions)
    uncertainty = 1.0 - agreement
    if agreement < 1.0:
        return PairwiseVerdict(
            assessor=port.assessor,
            rubric_id=rubric.rubric_id,
            rubric_revision=rubric.revision,
            outcome=PairwiseOutcome.UNCERTAIN,
            agreement=agreement,
            uncertainty=uncertainty,
            orders=tuple(orders),
        )
    return PairwiseVerdict(
        assessor=port.assessor,
        rubric_id=rubric.rubric_id,
        rubric_revision=rubric.revision,
        outcome=PairwiseOutcome.TIE if top is None else PairwiseOutcome.WIN,
        winner_label=top,
        agreement=agreement,
        uncertainty=uncertainty,
        orders=tuple(orders),
    )
