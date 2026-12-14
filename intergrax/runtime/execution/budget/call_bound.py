# © Artur Czarnecki. All rights reserved.

"""Per-call token bound of one root execution (AHS-W5-01).

A root execution may declare ABORT and, optionally, a per-call token ceiling (unset: the grant still
left at the moment of the call, so multi-call arms keep working while every call stays bounded).
While it is bound, every
model call is admitted only when the call's worst case (the ceiling) still fits in what the
canonical ledger has left of the grant, and the call is capped to that ceiling through
``max_tokens``. The decision is taken by the existing ``BudgetEnforcer`` against the canonical
ledger; this module holds no counter and no second authority. When nothing is bound, nothing
changes. An unknown remaining grant refuses the call (never treated as zero consumption).
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass

from intergrax.contracts.run_budget import BudgetEnforcementMode, BudgetPolicy, RunBudget
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetEnforcer, BudgetExceededError


@dataclass(frozen=True, slots=True)
class CallTokenBound:
    """Admitted grant and per-call ceiling of one root execution; enforcement is always ABORT."""

    grant: RunBudget
    # Worst-case tokens of one call. None: the grant still left at the moment of the call.
    ceiling: int | None = None
    run_id: str = ""


_ACTIVE_BOUND: ContextVar[CallTokenBound | None] = ContextVar("igx_call_token_bound", default=None)


def bind_call_token_bound(bound: CallTokenBound) -> Token[CallTokenBound | None]:
    if bound.ceiling is not None and bound.ceiling <= 0:
        raise ValueError("per-call token ceiling must be positive")
    if bound.grant.max_total_tokens is None:
        raise ValueError("a per-call bound needs a finite token grant")
    return _ACTIVE_BOUND.set(bound)


def reset_call_token_bound(token: Token[CallTokenBound | None]) -> None:
    _ACTIVE_BOUND.reset(token)


def peek_call_token_bound() -> CallTokenBound | None:
    return _ACTIVE_BOUND.get()


def admit_model_call(max_tokens: int | None) -> int | None:
    """Admit one model call before dispatch; return the ``max_tokens`` to dispatch with.

    Unbound: ``max_tokens`` is returned unchanged. Bound: raises ``BudgetExceededError`` when the
    remaining grant is unknown or smaller than the ceiling, otherwise returns the request capped
    to the ceiling.
    """
    bound = _ACTIVE_BOUND.get()
    if bound is None:
        return max_tokens
    limit = bound.grant.max_total_tokens
    state = peek_active_execution_budget()
    if limit is None or state is None:
        raise BudgetExceededError("Budget exceeded: pre-call token grant unknown")
    remaining = state.ledger.snapshot_root_available().max_total_tokens
    if remaining is None:
        raise BudgetExceededError("Budget exceeded: pre-call remaining token grant unknown")
    worst_case = bound.ceiling if bound.ceiling is not None else max(remaining, 1)
    enforcer = BudgetEnforcer(bound.grant, BudgetPolicy(enforcement_mode=BudgetEnforcementMode.ABORT))
    enforcer.check_call_worst_case(
        run_id=bound.run_id,
        consumed_tokens=max(limit - remaining, 0),
        worst_case_tokens=worst_case,
    )
    cap = bound.ceiling if bound.ceiling is not None else remaining
    if max_tokens is None:
        return cap
    return min(max_tokens, cap)


__all__ = [
    "CallTokenBound",
    "admit_model_call",
    "bind_call_token_bound",
    "peek_call_token_bound",
    "reset_call_token_bound",
]
