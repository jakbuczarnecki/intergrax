# © Artur Czarnecki. All rights reserved.

"""Blinded pairwise comparison of two arms through the existing assessor path (AHE-W3-02).

The comparator is the host-injected assessor port (no second judge): ``PairwiseAssessorPort``
extends ``RubricAssessorPort`` with an optional ``assess_pair`` that receives both blinded
submissions in slot order (first, second). The pair is judged twice with the slots swapped,
so a judge that favours a slot disagrees with itself and the verdict is ``UNCERTAIN``.

An assessor without ``assess_pair`` cannot be position-swapped: the verdict is
``POSITION_SWAP_UNSUPPORTED``, never a win. An assessor outage (exception or no answer) is an
abstention: no winner, no agreement or uncertainty figure, and no further judge call.
Model consumption follows the rubric-assessment path (AHS-W3-03): the comparator hands the usage
an answer reports to the assessor (``PairwiseUsageSink``), and the owner of that assessor drains it
through ``drain_model_usages`` (recorded as ``ASSESSMENT_CALL``, or charged to the per-run budget
when the accounting cannot record it, exclusively). The comparator itself never records or
charges, so nothing is counted twice. A call that reports no usage (an outage, or an unmetered
judge) leaves its consumption unknown; no zero is invented.
"""

from __future__ import annotations

import threading
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from intergrax.contracts.evaluation_contracts import EvalContractError, EvalDataset, EvalRevisionRef
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission, blind_pair
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import ArmEvidence
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import Rubric, RubricAssessorPort
from intergrax.runtime.execution.budget.aggregate_accounting import ModelUsage


class PairwisePreference(StrEnum):
    FIRST = "first"
    SECOND = "second"
    TIE = "tie"


class PairwiseAnswer(BaseModel):
    """Assessor answer for one ordered pair, with the consumption it reports (None = unknown)."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    preference: PairwisePreference
    # The model usage of this call; None when the judge reports none (unknown, never zero).
    usage: ModelUsage | None = None


@runtime_checkable
class PairwiseAssessorPort(RubricAssessorPort, Protocol):
    def assess_pair(self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission) -> PairwiseAnswer | None:
        """Judge two blinded submissions presented in slot order, or return ``None`` to abstain."""
        ...


@runtime_checkable
class PairwiseUsageSink(Protocol):
    """An assessor that takes the usage of its pairwise calls and reports it through its drain."""

    def record_model_usage(self, usage: ModelUsage) -> None: ...


class PairwiseUsageLedger:
    """Thread-safe usage ledger an assessor can embed to satisfy ``PairwiseUsageSink`` and the drain.

    ``drain_model_usages`` and ``drain_model_wall_seconds`` have the shape the search controller
    drains for assessors. The wall time is not measured here, so it is reported as unknown.
    """

    def __init__(self) -> None:
        self._usages: list[ModelUsage] = []
        self._lock = threading.Lock()

    def record_model_usage(self, usage: ModelUsage) -> None:
        with self._lock:
            self._usages.append(usage)

    def drain_model_usages(self) -> tuple[ModelUsage, ...]:
        with self._lock:
            drained, self._usages = tuple(self._usages), []
        return drained

    def drain_model_wall_seconds(self) -> float | None:
        return None


class ComparisonIdRegistry:
    """Remembers the comparison ids already judged, so an id (and its labels) is never reused.

    One registry covers one comparator or session scope; inject a shared one to widen it. The
    claim is atomic. The comparator claims an id only after blinding succeeded, so the
    ``missing_output`` abstention (no judge call) leaves the id free for a retry.
    """

    def __init__(self) -> None:
        self._seen: set[tuple[str, str]] = set()
        self._lock = threading.Lock()

    def claim(self, tenant_id: str, comparison_id: str) -> None:
        key = (tenant_id, comparison_id)
        with self._lock:
            if key in self._seen:
                raise EvalContractError("comparison_id was already used")
            self._seen.add(key)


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
    # The two labels that were compared; empty when nothing was blinded.
    labels: tuple[str, ...] = ()
    winner_label: str | None = None
    # Share of order results that agree with the most common conclusion; None when unmeasured.
    agreement: float | None = Field(default=None, ge=0.0, le=1.0)
    # 1 - agreement: how much the conclusion depends on presentation order; None when unmeasured.
    uncertainty: float | None = Field(default=None, ge=0.0, le=1.0)
    orders: tuple[PairwiseOrderResult, ...] = ()
    abstention_reason: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> PairwiseVerdict:
        if (self.winner_label is not None) != (self.outcome is PairwiseOutcome.WIN):
            raise ValueError("winner_label is set if and only if the outcome is a win")
        if self.winner_label is not None and self.winner_label not in self.labels:
            raise ValueError("winner_label must be one of the compared labels")
        if (self.agreement is None) != (self.uncertainty is None):
            raise ValueError("agreement and uncertainty are reported together or not at all")
        if self.agreement is not None and self.uncertainty is not None:
            if abs(self.agreement + self.uncertainty - 1.0) > 1e-9:
                raise ValueError("agreement and uncertainty must add up to 1")
            if (self.outcome is PairwiseOutcome.UNCERTAIN) != (self.agreement < 1.0):
                raise ValueError("uncertain outcome if and only if agreement is below 1")
        measured = {PairwiseOutcome.WIN, PairwiseOutcome.TIE, PairwiseOutcome.UNCERTAIN}
        if (self.agreement is not None) != (self.outcome in measured):
            raise ValueError("agreement is reported exactly when the comparison was measured")
        return self


def _judge_order(
    port: PairwiseAssessorPort,
    rubric: Rubric,
    first: BlindedSubmission,
    second: BlindedSubmission,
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
    if answer is not None and answer.usage is not None:
        if not isinstance(port, PairwiseUsageSink):
            answer, reason = None, "usage_unrecordable"
        else:
            try:
                port.record_model_usage(answer.usage)
            except Exception as exc:  # noqa: BLE001 - spend that cannot be recorded makes the answer unusable
                answer, reason = None, f"usage_recording_failed:{type(exc).__name__}"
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
    salt: bytes,
    tenant_id: str,
    dataset: EvalDataset,
    left: ArmEvidence,
    right: ArmEvidence,
    comparison_id: str,
    registry: ComparisonIdRegistry,
) -> PairwiseVerdict:
    """Blind two arms for one comparison, judge them in both slot orders, report the verdict.

    Blinding (union redaction, labels scoped to ``comparison_id``) happens here, so the judge
    can only ever see what ``blind_pair`` produced. A reused or blank ``comparison_id`` is
    refused. An arm without output for every scenario makes the comparison abstain.
    """
    pair = blind_pair(
        salt=salt, tenant_id=tenant_id, dataset=dataset, left=left, right=right, comparison_id=comparison_id
    )

    def verdict(outcome: PairwiseOutcome, **kwargs: Any) -> PairwiseVerdict:
        labels = () if pair is None else tuple(sorted((pair[0].label, pair[1].label)))
        return PairwiseVerdict(
            assessor=port.assessor,
            rubric_id=rubric.rubric_id,
            rubric_revision=rubric.revision,
            outcome=outcome,
            labels=labels,
            **kwargs,
        )

    if pair is None:
        return verdict(PairwiseOutcome.ABSTAINED, abstention_reason="missing_output")
    registry.claim(tenant_id, comparison_id)
    if not isinstance(port, PairwiseAssessorPort):
        return verdict(PairwiseOutcome.POSITION_SWAP_UNSUPPORTED, abstention_reason="assessor_has_no_pairwise_method")
    one, two = sorted(pair, key=lambda item: item.label)
    orders: list[PairwiseOrderResult] = []
    for first, second in ((one, two), (two, one)):
        result = _judge_order(port, rubric, first, second)
        orders.append(result)
        if result.abstention_reason is not None:
            # No further judge call after an outage.
            return verdict(PairwiseOutcome.ABSTAINED, orders=tuple(orders), abstention_reason=result.abstention_reason)
    conclusions = [None if item.tie else item.winner_label for item in orders]
    top = max(set(conclusions), key=conclusions.count)
    agreement = conclusions.count(top) / len(conclusions)
    measured = {"agreement": agreement, "uncertainty": 1.0 - agreement, "orders": tuple(orders)}
    if agreement < 1.0:
        return verdict(PairwiseOutcome.UNCERTAIN, **measured)
    if top is None:
        return verdict(PairwiseOutcome.TIE, **measured)
    return verdict(PairwiseOutcome.WIN, winner_label=top, **measured)
