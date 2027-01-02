# © Artur Czarnecki. All rights reserved.

"""AHS-W5-02/03: expected-value allocation of the remaining budget and dominated-candidate pruning.

A decision here dispatches and admits nothing and raises no limit: the accounting authority still
decides every reservation. Evidence is only read, never removed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import (
    AdasStopReason,
    AdasTrialObservation,
    AdasValueAssumptions,
    decide_continuation,
    improvement_estimate,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasBudgetVerdict,
    is_known_amount,
)


@dataclass(frozen=True, slots=True)
class AdasExperimentProposal:
    """One candidate that could get one more trial; the expected amounts are upper bounds."""

    candidate_id: str
    expected_tokens: float | None
    expected_monetary: float | None
    #: Candidate-specific prior; ``None`` keeps the declared assumption.
    prior_success_probability: float | None = None
    prior_gain: float | None = None


@dataclass(frozen=True, slots=True)
class AdasValueJustification:
    """Why one candidate was or was not dispatched, with every input of the expected value."""

    candidate_id: str
    dispatch: bool
    reason: str
    success_probability: float
    gain: float
    expected_improvement: float
    min_expected_improvement: float
    observations: int
    expected_tokens: float | None
    expected_monetary: float | None
    #: Allowance left when this candidate was considered (after those allocated before it).
    remaining_executions: int
    remaining_tokens: float
    remaining_monetary: float


@dataclass(frozen=True, slots=True)
class AdasAllocation:
    """Decisions in the order the remaining budget was given out."""

    justifications: tuple[AdasValueJustification, ...]
    stop_reason: AdasStopReason | None = None
    detail: str = ""

    @property
    def dispatch(self) -> tuple[str, ...]:
        return tuple(item.candidate_id for item in self.justifications if item.dispatch)


def dominated_candidates(history: Sequence[AdasTrialObservation]) -> dict[str, str]:
    """Dominated candidate id to the id dominating it, over complete and fully measured trials.

    Dominated means another candidate is at least as good in quality, tokens and cost and
    strictly better in one. An unmeasured trial neither dominates nor is dominated.
    """
    points: dict[str, tuple[float, float, float]] = {}
    for item in history:
        points.pop(item.candidate_id, None)
        result = item.evaluation
        if result is None or item.invalid or item.unsafe:
            continue
        quality, tokens, money = result.quality_score, item.tokens_consumed, item.monetary_consumed
        if quality is None or tokens is None or money is None:
            continue
        points[item.candidate_id] = (quality, -tokens, -money)
    dominated: dict[str, str] = {}
    for candidate_id, point in points.items():
        for other_id, other in points.items():
            if other != point and all(b >= a for a, b in zip(point, other, strict=True)):
                dominated[candidate_id] = other_id
                break
    return dominated


def allocate_experiments(
    proposals: Sequence[AdasExperimentProposal],
    *,
    budget: AdasBudgetVerdict,
    history: Sequence[AdasTrialObservation],
    assumptions: AdasValueAssumptions,
    max_trials: int,
    stop_on_objective: bool = True,
) -> AdasAllocation:
    """Give the remaining budget to the candidates with the highest expected improvement.

    ``max_trials`` is the cap still open (W2D caps); the allocation exceeds neither it nor the
    remaining executions, tokens or cost. Safety, budget, objective and invalid-candidate stops
    refuse everything. Without positive expected value a candidate is not dispatched.
    ``stop_on_objective=False`` lifts the objective stop only (composite re-evaluation).
    """
    if len({item.candidate_id for item in proposals}) != len(proposals):
        raise ValueError("duplicate candidate_id in proposals")
    overall = decide_continuation(
        budget=budget, history=history, assumptions=assumptions, stop_on_objective=stop_on_objective
    )
    hard_stop = overall.stop_reason
    # The overall expected value does not bind a candidate with its own prior.
    if hard_stop is AdasStopReason.INSUFFICIENT_EXPECTED_IMPROVEMENT:
        hard_stop = None
    remaining = budget.remaining
    executions = 0 if remaining is None else remaining.executions
    tokens = 0.0 if remaining is None else remaining.tokens
    monetary = 0.0 if remaining is None else remaining.monetary
    dominated = dominated_candidates(history)

    estimates: list[tuple[float, AdasExperimentProposal, float, float, int]] = []
    for proposal in proposals:
        own = [item for item in history if item.candidate_id == proposal.candidate_id]
        basis = own or list(history)
        chosen = assumptions
        if proposal.prior_success_probability is not None:
            chosen = replace(chosen, prior_success_probability=proposal.prior_success_probability)
        if proposal.prior_gain is not None:
            chosen = replace(chosen, prior_gain=proposal.prior_gain)
        probability, gain = improvement_estimate(basis, chosen)
        estimates.append((probability * gain, proposal, probability, gain, len(basis)))
    estimates.sort(key=lambda item: (-item[0], item[1].expected_monetary or 0.0, item[1].candidate_id))

    decisions: list[AdasValueJustification] = []
    given = 0
    for value, proposal, probability, gain, observations in estimates:
        cost_tokens, cost_money = proposal.expected_tokens, proposal.expected_monetary
        if hard_stop is not None:
            reason = hard_stop.value
        elif proposal.candidate_id in dominated:
            reason = f"dominated_by:{dominated[proposal.candidate_id]}"
        elif value <= 0 or value < assumptions.min_expected_improvement:
            reason = "no_positive_expected_value"
        elif (
            cost_tokens is None
            or cost_money is None
            or not (is_known_amount(cost_tokens) and is_known_amount(cost_money))
        ):
            reason = "expected_cost_unknown"
        elif given >= max_trials:
            reason = "trial_cap_reached"
        elif executions < 1 or cost_tokens > tokens or cost_money > monetary:
            reason = "exceeds_remaining_budget"
        else:
            reason = "justified"
        decisions.append(
            AdasValueJustification(
                candidate_id=proposal.candidate_id,
                dispatch=reason == "justified",
                reason=reason,
                success_probability=probability,
                gain=gain,
                expected_improvement=value,
                min_expected_improvement=assumptions.min_expected_improvement,
                observations=observations,
                expected_tokens=cost_tokens,
                expected_monetary=cost_money,
                remaining_executions=executions,
                remaining_tokens=tokens,
                remaining_monetary=monetary,
            )
        )
        if reason == "justified" and cost_tokens is not None and cost_money is not None:
            given += 1
            executions -= 1
            tokens -= cost_tokens
            monetary -= cost_money

    if hard_stop is not None:
        return AdasAllocation(tuple(decisions), hard_stop, overall.detail)
    if given:
        return AdasAllocation(tuple(decisions))
    reasons = {item.reason for item in decisions}
    if reasons & {"exceeds_remaining_budget"}:
        stop = AdasStopReason.BUDGET_EXHAUSTED
    elif "expected_cost_unknown" in reasons:
        stop = AdasStopReason.ACCOUNTING_UNRELIABLE
    else:
        stop = AdasStopReason.NO_CANDIDATE_CAN_BEAT_BASELINE
    return AdasAllocation(tuple(decisions), stop, ", ".join(sorted(reasons)) or "no candidate left")
