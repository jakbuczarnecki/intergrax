# © Artur Czarnecki. All rights reserved.

"""Per-call token bound of one root execution (AHS-W5-01).

A root execution may declare ABORT and, optionally, a per-call token ceiling and the model routes it
may use. While it is bound, every model call is admitted before dispatch against the canonical
ledger through the existing ``BudgetEnforcer``; this module holds no budget counter of its own and no
second authority, only the reservations of the calls in flight.

Worst case of one call = input estimate + output cap. The ledger charges input plus output, so both
count. The input estimate is an upper bound (``estimate_input_tokens_upper_bound``). The output cap
is limited to what the grant still holds after the calls already in flight and after the input of
this call. A call is refused when nothing is left, when its route is not a declared one, or when the
ledger or the grant is unknown. The worst case of each admitted call stays reserved until the call
settles (success, error or the end of a stream), so concurrent calls of one arm cannot both be
admitted against the same remaining tokens. When nothing is bound, nothing changes.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

from intergrax.contracts.run_budget import BudgetEnforcementMode, BudgetPolicy, RunBudget
from intergrax.runtime.execution.active_execution_budget import peek_active_execution_budget
from intergrax.runtime.execution.budget.ledger import ExecutionBudgetLedger
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetEnforcer, BudgetExceededError

# Tokens added on top of the argument bytes: provider message framing, system and structured-output
# instructions an adapter may add itself.
_FRAMING_TOKENS_PER_MESSAGE = 8
_FIXED_OVERHEAD_TOKENS = 256
_MAX_DEPTH = 12
_UNWALKED_BYTES = 100_000
_NON_PROMPT_ARGUMENTS = frozenset({"temperature", "max_tokens", "run_id", "tool_choice"})


def _text_bytes(value: Any, seen: set[int], depth: int) -> int:
    """UTF-8 bytes of every text reachable in ``value``; ``repr`` is not used, because a type may redact it."""
    if value is None or isinstance(value, bool | int | float):
        return len(str(value).encode("utf-8")) if value is not None else 0
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, bytes | bytearray):
        return len(value)
    if id(value) in seen or depth > _MAX_DEPTH:
        # A cycle or an over-deep structure is not walked: charge a large fixed amount, never zero.
        return _UNWALKED_BYTES
    seen = seen | {id(value)}
    if isinstance(value, dict):
        return sum(_text_bytes(k, seen, depth + 1) + _text_bytes(v, seen, depth + 1) for k, v in value.items())
    if isinstance(value, list | tuple | set | frozenset):
        return sum(_text_bytes(item, seen, depth + 1) + _FRAMING_TOKENS_PER_MESSAGE for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return sum(_text_bytes(getattr(value, f.name, None), seen, depth + 1) for f in fields(value))
    schema_of = getattr(value, "model_json_schema", None)
    if callable(schema_of) and isinstance(value, type):
        try:
            return len(json.dumps(schema_of()).encode("utf-8"))
        except Exception:
            return _UNWALKED_BYTES
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _text_bytes(dump(), seen, depth + 1)
        except Exception:
            return _UNWALKED_BYTES
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict):
        return _text_bytes(attributes, seen, depth + 1)
    return len(repr(value).encode("utf-8")) + _FRAMING_TOKENS_PER_MESSAGE


def estimate_input_tokens_upper_bound(args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
    """Upper bound of the input tokens of one call, from its arguments alone.

    Estimator: one token per UTF-8 byte of all text reachable in the prompt arguments (messages with
    their tool calls and names, tool definitions, the output model's JSON schema), plus a framing
    allowance per list item and a fixed overhead. A byte-level or sub-word tokenizer never yields more
    tokens than bytes, so the figure is safe, and deliberately several times larger than a tokenizer
    count for ordinary prose. ``repr`` is not used: a type may redact it.
    """
    values: list[Any] = list(args)
    values.extend(value for name, value in kwargs.items() if name not in _NON_PROMPT_ARGUMENTS)
    return _FIXED_OVERHEAD_TOKENS + sum(_text_bytes(value, set(), 0) for value in values)


@dataclass(slots=True, eq=False)
class _InFlight:
    """Worst-case tokens of the calls admitted and not yet settled, and the ledger they run against."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    reserved: int = 0
    ledger: ExecutionBudgetLedger | None = None


@dataclass(frozen=True, slots=True)
class CallTokenBound:
    """Admitted grant, optional per-call ceiling and optional declared routes of one root execution."""

    grant: RunBudget
    # Worst-case tokens of one whole call (input and output). None: the grant still left.
    ceiling: int | None = None
    run_id: str = ""
    # (provider slug, model id) the execution may use; None leaves the route open.
    routes: tuple[tuple[str, str], ...] | None = None
    _book: _InFlight = field(default_factory=_InFlight, compare=False, repr=False)

    def consumed_tokens(self) -> int | None:
        """Tokens the canonical ledger has charged so far; None when no call was ever admitted."""
        ledger = self._book.ledger
        limit = self.grant.max_total_tokens
        if ledger is None or limit is None:
            return None
        remaining = ledger.snapshot_root_available().max_total_tokens
        return None if remaining is None else max(limit - remaining, 0)


@dataclass(slots=True)
class CallAdmission:
    """One admitted call: the ``max_tokens`` to dispatch with and the reservation to release."""

    max_tokens: int
    reserved: int
    _bound: CallTokenBound
    _released: bool = False

    def release(self) -> None:
        """Release the reservation once the call settled (idempotent)."""
        book = self._bound._book
        with book.lock:
            if self._released:
                return
            self._released = True
            book.reserved = max(book.reserved - self.reserved, 0)

    def release_after(self, stream: Iterable[Any]) -> Iterator[Any]:
        """Hold the reservation until a streamed response is exhausted, failed or closed."""
        try:
            yield from stream
        finally:
            self.release()


_ACTIVE_BOUND: ContextVar[CallTokenBound | None] = ContextVar("igx_call_token_bound", default=None)
_ADMITTED_ADAPTER: ContextVar[int | None] = ContextVar("igx_call_admitted_adapter", default=None)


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


def mark_adapter_admitted(adapter_id: int) -> Token[int | None]:
    return _ADMITTED_ADAPTER.set(adapter_id)


def reset_adapter_admitted(token: Token[int | None]) -> None:
    _ADMITTED_ADAPTER.reset(token)


def adapter_already_admitted(adapter_id: int) -> bool:
    return _ADMITTED_ADAPTER.get() == adapter_id


def admit_model_call(
    max_tokens: int | None,
    *,
    input_tokens: int,
    route: tuple[str, str] | None = None,
) -> CallAdmission | None:
    """Admit one model call before dispatch; None when no bound is active.

    Raises ``BudgetExceededError`` when the route is not a declared one, the ledger or the grant is
    unknown, or the input plus at least one output token no longer fits after the calls in flight.
    """
    bound = _ACTIVE_BOUND.get()
    if bound is None:
        return None
    # A declared route with an empty provider prices the model whatever provider serves it.
    if bound.routes is not None and (
        route is None or (route not in bound.routes and ("", route[1]) not in bound.routes)
    ):
        raise BudgetExceededError("Budget exceeded: model route is not a declared priced route")
    limit = bound.grant.max_total_tokens
    state = peek_active_execution_budget()
    if limit is None or state is None:
        raise BudgetExceededError("Budget exceeded: pre-call token grant unknown")
    book = bound._book
    with book.lock:
        remaining = state.ledger.snapshot_root_available().max_total_tokens
        if remaining is None:
            raise BudgetExceededError("Budget exceeded: pre-call remaining token grant unknown")
        book.ledger = state.ledger
        consumed = max(limit - remaining, 0) + book.reserved
        room = remaining - book.reserved - input_tokens
        if bound.ceiling is not None:
            room = min(room, bound.ceiling - input_tokens)
        output = room if max_tokens is None else min(max_tokens, room)
        enforcer = BudgetEnforcer(bound.grant, BudgetPolicy(enforcement_mode=BudgetEnforcementMode.ABORT))
        enforcer.check_call_worst_case(
            run_id=bound.run_id,
            consumed_tokens=consumed,
            worst_case_tokens=input_tokens + max(output, 1),
        )
        if output <= 0:
            raise BudgetExceededError("Budget exceeded: no output tokens left within the per-call ceiling")
        book.reserved += input_tokens + output
        return CallAdmission(max_tokens=output, reserved=input_tokens + output, _bound=bound)


__all__ = [
    "CallAdmission",
    "CallTokenBound",
    "admit_model_call",
    "adapter_already_admitted",
    "bind_call_token_bound",
    "estimate_input_tokens_upper_bound",
    "mark_adapter_admitted",
    "peek_call_token_bound",
    "reset_adapter_admitted",
    "reset_call_token_bound",
]
