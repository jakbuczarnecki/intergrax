# © Artur Czarnecki. All rights reserved.

"""W5 expected-value experimentation and deterministic early stopping.

A decision to continue never raises a limit: it only says that one more experiment inside the
authorized aggregate budget is justified. It admits and dispatches nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum

from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateEvaluationResult,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetRefusal,
    AdasBudgetVerdict,
    AdasExperimentBudgetGuard,
    AdasExperimentScope,
    is_known_amount,
)


class AdasStopReason(str, Enum):  # noqa: UP042
    SAFETY_FAILURE = "safety_failure"
    BUDGET_EXHAUSTED = "budget_exhausted"
    ACCOUNTING_UNRELIABLE = "accounting_unreliable"
    OBJECTIVE_REACHED = "objective_reached"
    INVALID_CANDIDATES = "invalid_candidates"
    INSUFFICIENT_EXPECTED_IMPROVEMENT = "insufficient_expected_improvement"
    # No remaining candidate (untried, undominated, affordable) can be expected to beat the baseline.
    NO_CANDIDATE_CAN_BEAT_BASELINE = "no_candidate_can_beat_baseline"


_ACCOUNTING_REFUSALS = frozenset(
    {
        AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE,
        AdasBudgetRefusal.ACCOUNTING_UNKNOWN,
        AdasBudgetRefusal.ACCOUNTING_STALE,
        AdasBudgetRefusal.SCOPE_MISMATCH,
    }
)


@dataclass(frozen=True, slots=True)
class AdasTrialObservation:
    """What one finished trial showed; consumption is None when it was not measured."""

    candidate_id: str
    gate_passed: bool
    evaluation: AgentCandidateEvaluationResult | None = None
    selection_outcome: SearchSelectionOutcome | None = None
    utility_delta: float | None = None
    safety_violation: bool = False
    tokens_consumed: float | None = None
    monetary_consumed: float | None = None
    #: The candidate was dispatched and never reached an evaluation.
    unevaluated: bool = False

    @property
    def unsafe(self) -> bool:
        if self.safety_violation:
            return True
        result = self.evaluation
        if result is None:
            return False
        rates = (result.negative_pass_rate, result.adversarial_pass_rate)
        return any(rate is not None and rate < 1.0 for rate in rates)

    @property
    def invalid(self) -> bool:
        return (
            not self.gate_passed
            or self.unevaluated
            or (self.evaluation is not None and not self.evaluation.evidence_complete)
        )


@dataclass(frozen=True, slots=True)
class AdasValueAssumptions:
    """Declared prior for the value of one more experiment; there is no hidden default."""

    prior_success_probability: float
    prior_gain: float
    prior_weight: float
    min_expected_improvement: float
    max_consecutive_invalid: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.prior_success_probability <= 1.0:
            raise ValueError("prior_success_probability must be within [0, 1]")
        if not is_known_amount(self.prior_gain):
            raise ValueError("prior_gain must be finite and non-negative")
        if not is_known_amount(self.prior_weight) or self.prior_weight <= 0:
            raise ValueError("prior_weight must be finite and positive")
        if not is_known_amount(self.min_expected_improvement) or self.min_expected_improvement <= 0:
            raise ValueError("min_expected_improvement must be finite and positive")
        if type(self.max_consecutive_invalid) is not int or self.max_consecutive_invalid < 1:
            raise ValueError("max_consecutive_invalid must be a positive integer")


@dataclass(frozen=True, slots=True)
class AdasContinuationDecision:
    stop_reason: AdasStopReason | None
    detail: str
    expected_improvement: float | None = None

    @property
    def proceed(self) -> bool:
        return self.stop_reason is None


def improvement_estimate(
    history: Sequence[AdasTrialObservation], assumptions: AdasValueAssumptions
) -> tuple[float, float]:
    """Prior-smoothed chance that a trial improves, and the observed (or prior) gain."""
    gains = [
        item.utility_delta
        for item in history
        if item.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
        and item.utility_delta is not None
        and item.utility_delta > 0
    ]
    weight = assumptions.prior_weight
    probability = (len(gains) + assumptions.prior_success_probability * weight) / (len(history) + weight)
    gain = sum(gains) / len(gains) if gains else assumptions.prior_gain
    return probability, gain


def expected_improvement(history: Sequence[AdasTrialObservation], assumptions: AdasValueAssumptions) -> float:
    """Prior-smoothed chance that a trial improves, times the observed (or prior) gain."""
    probability, gain = improvement_estimate(history, assumptions)
    return probability * gain


def _unsafe(history: Sequence[AdasTrialObservation]) -> tuple[AdasStopReason, str] | None:
    unsafe = next((item for item in history if item.unsafe), None)
    if unsafe is None:
        return None
    return AdasStopReason.SAFETY_FAILURE, f"safety failure on candidate {unsafe.candidate_id}"


def _objective_reached(history: Sequence[AdasTrialObservation]) -> bool:
    return any(
        item.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE and not item.invalid for item in history
    )


def _too_many_invalid(
    history: Sequence[AdasTrialObservation], assumptions: AdasValueAssumptions
) -> tuple[AdasStopReason, str] | None:
    trailing = 0
    for item in reversed(history):
        if not item.invalid:
            break
        trailing += 1
    if trailing < assumptions.max_consecutive_invalid:
        return None
    return AdasStopReason.INVALID_CANDIDATES, f"{trailing} consecutive invalid candidates"


def arm_stop_reason(
    history: Sequence[AdasTrialObservation], assumptions: AdasValueAssumptions, *, stop_on_objective: bool
) -> AdasStopReason | None:
    """The evidence stop that keeps a further arm from starting, in ``decide_continuation`` order.

    Budget is not part of it: admission refuses an arm that does not fit.
    """
    unsafe = _unsafe(history)
    if unsafe is not None:
        return unsafe[0]
    if stop_on_objective and _objective_reached(history):
        return AdasStopReason.OBJECTIVE_REACHED
    invalid = _too_many_invalid(history, assumptions)
    return None if invalid is None else invalid[0]


def decide_continuation(
    *,
    budget: AdasBudgetVerdict,
    history: Sequence[AdasTrialObservation],
    assumptions: AdasValueAssumptions,
    stop_on_objective: bool = True,
) -> AdasContinuationDecision:
    """Deterministic precedence: safety, budget, objective, invalid candidates, expected value.

    A reached objective ends the exploration of further candidates. Only the re-evaluation of a
    composite of already successful candidates passes ``stop_on_objective=False``.
    """

    def stop(reason: AdasStopReason, detail: str, value: float | None = None) -> AdasContinuationDecision:
        return AdasContinuationDecision(reason, detail, value)

    unsafe = _unsafe(history)
    if unsafe is not None:
        return stop(*unsafe)
    if not budget.admitted or budget.remaining is None:
        refusal = budget.refusal or AdasBudgetRefusal.ACCOUNTING_UNKNOWN
        reason = (
            AdasStopReason.ACCOUNTING_UNRELIABLE if refusal in _ACCOUNTING_REFUSALS else AdasStopReason.BUDGET_EXHAUSTED
        )
        return stop(reason, refusal.value)
    if stop_on_objective and _objective_reached(history):
        return stop(AdasStopReason.OBJECTIVE_REACHED, "a candidate met the objective")
    invalid = _too_many_invalid(history, assumptions)
    if invalid is not None:
        return stop(*invalid)

    value = expected_improvement(history, assumptions)
    if value < assumptions.min_expected_improvement:
        return stop(AdasStopReason.INSUFFICIENT_EXPECTED_IMPROVEMENT, "expected improvement below threshold", value)
    # Projected cost of one more trial is the mean measured one; an unmeasured trial gives no projection.
    if history:
        tokens = [item.tokens_consumed for item in history if item.tokens_consumed is not None]
        monetary = [item.monetary_consumed for item in history if item.monetary_consumed is not None]
        if len(tokens) != len(history) or len(monetary) != len(history):
            return stop(AdasStopReason.ACCOUNTING_UNRELIABLE, "a previous trial has unmeasured consumption", value)
        if sum(tokens) / len(tokens) > budget.remaining.tokens:
            return stop(AdasStopReason.BUDGET_EXHAUSTED, "projected tokens exceed the remaining allowance", value)
        if sum(monetary) / len(monetary) > budget.remaining.monetary:
            return stop(AdasStopReason.BUDGET_EXHAUSTED, "projected cost exceeds the remaining allowance", value)
    return AdasContinuationDecision(None, "further experiment justified inside the authorized budget", value)


@dataclass(frozen=True, slots=True)
class AdasContinuationGate:
    """Controller hook: is the candidate trial still worth dispatching."""

    budget_guard: AdasExperimentBudgetGuard
    assumptions: AdasValueAssumptions
    history: tuple[AdasTrialObservation, ...] = ()
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def decide(self, requested: AdasExperimentScope) -> AdasContinuationDecision:
        return decide_continuation(
            budget=self.budget_guard.check(requested=requested, now=self.clock()),
            history=self.history,
            assumptions=self.assumptions,
        )
