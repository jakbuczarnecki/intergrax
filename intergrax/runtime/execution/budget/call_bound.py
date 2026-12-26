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

Settlement never charges less than was possibly spent. A call that failed, a stream that was cut short,
abandoned or closed early, and a call that reported no usage are settled at their reserved worst case
(the part the provider usage did not already charge is charged to the canonical ledger when the
call settles). A stream that was never started dispatched nothing and charges nothing. A call that
carries a non-text attachment (image, audio, file) is refused: its token cost cannot be bounded from the
reference, and no per-attachment worst case is configured.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from contextvars import ContextVar, Token
from dataclasses import dataclass, field, fields, is_dataclass
from types import GeneratorType

from intergrax.contracts.run_budget import BudgetEnforcementMode, BudgetPolicy, RunBudget
from intergrax.llm.messages import AttachmentRef
from intergrax.runtime.execution.active_execution_budget import ActiveExecutionBudgetState, peek_active_execution_budget
from intergrax.runtime.execution.budget.call_charge_context import (
    activate_admission,
    deactivate_admission,
    note_call_charged,
)
from intergrax.runtime.execution.budget.ledger import ROOT_BUDGET_POOL_PARENT, ExecutionBudgetLedger
from intergrax.runtime.execution.budget.models import BudgetUsageTotals
from intergrax.runtime.nexus.budget.budget_enforcer import BudgetEnforcer, BudgetExceededError
from intergrax.utils import attribute_access

# Tokens added on top of the argument bytes: provider message framing, system and structured-output
# instructions an adapter may add itself.
_FRAMING_TOKENS_PER_MESSAGE = 8
_FIXED_OVERHEAD_TOKENS = 256
_MAX_DEPTH = 12
_UNWALKED_BYTES = 100_000
_LOG = logging.getLogger(__name__)
_UNKNOWN_PRICE = "model price is unknown and a cost limit is set"
_COST_DOES_NOT_FIT = "the worst-case cost of the call exceeds the remaining cost"
# Output cap of a cost-only admission when the caller set none.
COST_ONLY_DEFAULT_OUTPUT_TOKENS = 4096
_NON_TEXT_PART_TYPES = frozenset(
    {"image", "image_url", "input_image", "audio", "input_audio", "file", "input_file", "video", "document"}
)
_NON_PROMPT_ARGUMENTS = frozenset({"temperature", "max_tokens", "run_id", "tool_choice"})


class NonTextInputError(ValueError):
    """The call carries a non-text part whose token cost cannot be bounded from its reference."""


def _text_bytes(value: object, seen: set[int], depth: int) -> int:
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
    if isinstance(value, AttachmentRef):
        raise NonTextInputError("non-text attachment")
    if isinstance(value, dict):
        if value.get("type") in _NON_TEXT_PART_TYPES or "image_url" in value or "input_audio" in value:
            raise NonTextInputError("non-text content part")
        return sum(_text_bytes(k, seen, depth + 1) + _text_bytes(v, seen, depth + 1) for k, v in value.items())
    if isinstance(value, list | tuple | set | frozenset):
        return sum(_text_bytes(item, seen, depth + 1) + _FRAMING_TOKENS_PER_MESSAGE for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return sum(_text_bytes(attribute_access.optional(value, f.name, None), seen, depth + 1) for f in fields(value))
    schema_of = attribute_access.optional(value, "model_json_schema", None)
    if callable(schema_of) and isinstance(value, type):
        try:
            return len(json.dumps(schema_of()).encode("utf-8"))
        except Exception:
            return _UNWALKED_BYTES
    dump = attribute_access.optional(value, "model_dump", None)
    if callable(dump):
        try:
            return _text_bytes(dump(), seen, depth + 1)
        except Exception:
            return _UNWALKED_BYTES
    attributes = attribute_access.optional(value, "__dict__", None)
    if isinstance(attributes, dict):
        return _text_bytes(attributes, seen, depth + 1)
    return len(repr(value).encode("utf-8")) + _FRAMING_TOKENS_PER_MESSAGE


def estimate_input_tokens_upper_bound(args: tuple[object, ...], kwargs: dict[str, object]) -> int:
    """Upper bound of the input tokens of one call, from its arguments alone.

    Estimator: one token per UTF-8 byte of all text reachable in the prompt arguments (messages with
    their tool calls and names, tool definitions, the output model's JSON schema), plus a framing
    allowance per list item and a fixed overhead. A byte-level or sub-word tokenizer never yields more
    tokens than bytes, so the figure is safe, and deliberately several times larger than a tokenizer
    count for ordinary prose. ``repr`` is not used: a type may redact it. A non-text attachment or
    content part (image, audio, file) raises ``NonTextInputError``: its tokens are not a function of its
    reference (a URI length says nothing about an image), and no per-attachment worst case exists.
    """
    values: list[object] = list(args)
    values.extend(value for name, value in kwargs.items() if name not in _NON_PROMPT_ARGUMENTS)
    return _FIXED_OVERHEAD_TOKENS + sum(_text_bytes(value, set(), 0) for value in values)


@dataclass(slots=True, eq=False)
class _InFlight:
    """Worst-case tokens of the calls admitted and not yet settled, and the ledger they run against."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    reserved: int = 0
    ledger: ExecutionBudgetLedger | None = None
    admitted: int = 0


@dataclass(frozen=True, slots=True)
class CallTokenBound:
    """Admitted grant, optional per-call ceiling and optional declared routes of one root execution."""

    grant: RunBudget
    # Worst-case tokens of one whole call (input and output). None: the grant still left.
    ceiling: int | None = None
    run_id: str = ""
    # (provider slug, model id) the execution may use; None leaves the route open.
    routes: tuple[tuple[str, str], ...] | None = None
    # Calls the execution may run at the same time; with no explicit ``max_tokens`` and no ceiling each
    # call is capped to its fair share (the grant left divided by this), so that many calls fit at once.
    call_parallelism: int = 1
    _book: _InFlight = field(default_factory=_InFlight, compare=False, repr=False)

    def consumed_tokens(self) -> int | None:
        """Tokens the canonical ledger has charged so far; None when no call was ever admitted."""
        with self._book.lock:
            ledger = self._book.ledger
        limit = self.grant.max_total_tokens
        if ledger is None or limit is None:
            return None
        remaining = ledger.snapshot_root_available().max_total_tokens
        return None if remaining is None else max(limit - remaining, 0)

    def calls_admitted(self) -> int:
        with self._book.lock:
            return self._book.admitted


@dataclass(slots=True, eq=False)
class CallAdmission:
    """One admitted call: the ``max_tokens`` to dispatch with and the reservation to settle."""

    # None: cost-only admission of a call that needs no output cap.
    max_tokens: int | None
    reserved: int
    # None: the call is admitted for its cost only; no per-call token bound is active.
    _bound: CallTokenBound | None
    _state: ActiveExecutionBudgetState
    charged: int = 0
    route: tuple[str, str] | None = None
    # Worst-case price reserved for this call; 0 when no cost limit applies to it.
    reserved_cost_micros: int = 0
    charged_cost_micros: int = 0
    _settled: bool = False

    def note_cost_charged(self, micros: int) -> None:
        """Price of the provider usage already recorded on the canonical ledger."""
        self.charged_cost_micros += max(int(micros), 0)

    def note_charged(self, tokens: int) -> None:
        """Tokens the provider usage of this call already charged to the canonical ledger."""
        self.charged += max(int(tokens), 0)

    def release(self) -> None:
        """Release without charging (nothing was dispatched); idempotent."""
        self.settle(completed=True, dispatched=False)

    def settle(self, *, completed: bool, dispatched: bool = True) -> None:
        """Settle the call and release its reservation (idempotent).

        A call that did not complete, or completed without any reported usage, is charged up to its
        reserved worst case; the charge is made before the reservation is released, so the room is never
        offered to another call while it is still unaccounted.
        """
        book = None if self._bound is None else self._bound._book
        cost_book = self._state.ledger.call_cost_book
        with book.lock if book is not None else nullcontext(), cost_book.lock:
            if self._settled:
                return
            self._settled = True
            try:
                if dispatched and (not completed or self.charged <= 0):
                    top_up = max(self.reserved - self.charged, 0)
                    if top_up > 0:
                        ledger = self._state.ledger
                        ledger.ensure_shared_participant(
                            self._state.execution_id, parent_execution_id=ROOT_BUDGET_POOL_PARENT
                        )
                        ledger.consume_budget(self._state.execution_id, BudgetUsageTotals(total_tokens=top_up))
                        self.charged += top_up
                if dispatched and self.reserved_cost_micros and (not completed or self.charged_cost_micros <= 0):
                    cost_top_up = max(self.reserved_cost_micros - self.charged_cost_micros, 0)
                    if cost_top_up > 0:
                        ledger = self._state.ledger
                        ledger.ensure_shared_participant(
                            self._state.execution_id, parent_execution_id=ROOT_BUDGET_POOL_PARENT
                        )
                        # The spend is recorded even when it overruns; later admissions are refused.
                        ledger.charge_cost(self._state.execution_id, cost_top_up)
                        self.charged_cost_micros += cost_top_up
            finally:
                if book is not None:
                    book.reserved = max(book.reserved - self.reserved, 0)
                cost_book.reserved_micros = max(cost_book.reserved_micros - self.reserved_cost_micros, 0)


class GuardedStream:
    """A streamed response that holds its reservation until it is exhausted, failed, closed or dropped.

    The provider usage of the stream is charged while it is iterated, so each step runs with this call
    active. Exhaustion settles the call; a failure, ``close()`` or garbage collection before that settles it
    at the reserved worst case; a stream that was never started dispatched nothing and charges nothing.
    """

    def __init__(self, inner: Iterable[object], admission: CallAdmission) -> None:
        self._inner = inner
        self._iterator: Iterator[object] | None = None
        self._admission = admission
        # A generator that was created and not yet advanced has dispatched nothing (it has a frame and is
        # neither running nor suspended at a yield); every other iterable counts as started.
        self._started = not (
            isinstance(inner, GeneratorType)
            and inner.gi_frame is not None
            and not inner.gi_running
            and not inner.gi_suspended
        )

    def __iter__(self) -> GuardedStream:
        return self

    def __next__(self) -> object:
        self._started = True
        token = activate_admission(self._admission)
        try:
            if self._iterator is None:
                self._iterator = iter(self._inner)
            return next(self._iterator)
        except StopIteration:
            self._admission.settle(completed=True)
            raise
        except BaseException:
            self._admission.settle(completed=False)
            raise
        finally:
            deactivate_admission(token)

    def close(self) -> None:
        token = activate_admission(self._admission)
        try:
            closer = attribute_access.optional(self._inner, "close", None)
            if callable(closer):
                closer()
        finally:
            deactivate_admission(token)
            self._admission.settle(completed=False, dispatched=self._started)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            _LOG.warning("call bound: a dropped stream could not be settled", exc_info=True)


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
        if max_tokens is None:
            # No explicit cap: the call gets its fair share of what is left, not all of it, so that the
            # calls the execution may run at once each fit. The cap is enforced as ``max_tokens``.
            share = (remaining // max(bound.call_parallelism, 1)) - input_tokens
            output = min(room, share) if bound.ceiling is None else room
        else:
            output = min(max_tokens, room)
        enforcer = BudgetEnforcer(bound.grant, BudgetPolicy(enforcement_mode=BudgetEnforcementMode.ABORT))
        enforcer.check_call_worst_case(
            run_id=bound.run_id,
            consumed_tokens=consumed,
            worst_case_tokens=input_tokens + max(output, 1),
        )
        if output <= 0:
            raise BudgetExceededError("Budget exceeded: no output tokens left within the per-call ceiling")
        cost = _admit_call_cost(state, route, input_tokens=input_tokens, output_tokens=output)
        book.reserved += input_tokens + output
        book.admitted += 1
        return CallAdmission(
            max_tokens=output,
            reserved=input_tokens + output,
            route=route,
            reserved_cost_micros=cost,
            _bound=bound,
            _state=state,
        )


def _admit_call_cost(
    state: ActiveExecutionBudgetState,
    route: tuple[str, str] | None,
    *,
    input_tokens: int,
    output_tokens: int,
) -> int:
    """Reserve the worst-case price of the call under a cost limit (0 without one); refuse what does not fit."""
    ledger = state.ledger
    if not ledger.cost_tracked():
        return 0
    refusal = ledger.cost_admission_error(state.execution_id)
    if refusal is not None:
        raise BudgetExceededError(f"Budget exceeded: {refusal}")
    cost_book = ledger.call_cost_book
    with cost_book.lock:
        available = ledger.cost_available_micros(state.execution_id)
        if available is None:
            return 0
        worst = None
        if route is not None:
            worst = ledger.price_call(
                provider=route[0], model_id=route[1], input_tokens=input_tokens, output_tokens=output_tokens
            )
        if worst is None:
            raise BudgetExceededError(f"Budget exceeded: {_UNKNOWN_PRICE}")
        if worst > available - cost_book.reserved_micros:
            raise BudgetExceededError(f"Budget exceeded: {_COST_DOES_NOT_FIT}")
        cost_book.reserved_micros += worst
    return worst


def cost_limit_active() -> bool:
    """Whether a cost limit applies to the active execution."""
    state = peek_active_execution_budget()
    if state is None or not state.ledger.cost_tracked():
        return False
    return state.ledger.cost_available_micros(state.execution_id) is not None


def admit_cost_only_call(
    max_tokens: int | None,
    *,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    route: tuple[str, str],
) -> CallAdmission | None:
    """Admit a call without a per-call token bound against the cost limit; None when no limit applies.

    The call is refused when its route has no known price or its worst case does not fit. A priced
    output is capped to what the remaining cost affords, and without an explicit ``max_tokens`` to
    ``COST_ONLY_DEFAULT_OUTPUT_TOKENS``, so the worst case is finite.
    """
    state = peek_active_execution_budget()
    if state is None or not cost_limit_active():
        return None
    ledger = state.ledger
    refusal = ledger.cost_admission_error(state.execution_id)
    if refusal is not None:
        raise BudgetExceededError(f"Budget exceeded: {refusal}")
    provider, model_id = route
    output_rate = ledger.price_call(provider=provider, model_id=model_id, input_tokens=0, output_tokens=1000)
    if output_rate is None:
        raise BudgetExceededError(f"Budget exceeded: {_UNKNOWN_PRICE}")
    try:
        input_tokens = estimate_input_tokens_upper_bound(args, kwargs)
    except NonTextInputError:
        raise BudgetExceededError(
            "Budget exceeded: a call with a non-text attachment cannot be bounded without a declared worst case"
        ) from None
    cost_book = ledger.call_cost_book
    with cost_book.lock:
        available = ledger.cost_available_micros(state.execution_id)
        if available is None:
            return None
        room = available - cost_book.reserved_micros
        input_cost = ledger.price_call(provider=provider, model_id=model_id, input_tokens=input_tokens, output_tokens=0)
        if input_cost is None:
            raise BudgetExceededError(f"Budget exceeded: {_UNKNOWN_PRICE}")
        output = max_tokens
        if output_rate > 0:
            requested = max_tokens if max_tokens is not None else COST_ONLY_DEFAULT_OUTPUT_TOKENS
            output = min(requested, (room - input_cost) * 1000 // output_rate)
            if output <= 0:
                raise BudgetExceededError(f"Budget exceeded: {_COST_DOES_NOT_FIT}")
        priced_output = output if output is not None else COST_ONLY_DEFAULT_OUTPUT_TOKENS
        worst = ledger.price_call(
            provider=provider, model_id=model_id, input_tokens=input_tokens, output_tokens=priced_output
        )
        if worst is None or worst > room:
            raise BudgetExceededError(f"Budget exceeded: {_COST_DOES_NOT_FIT}")
        cost_book.reserved_micros += worst
    return CallAdmission(
        max_tokens=output,
        reserved=0,
        route=route,
        reserved_cost_micros=worst,
        _bound=None,
        _state=state,
    )


def admit_call(
    max_tokens: int | None,
    *,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    route: tuple[str, str] | None,
) -> CallAdmission | None:
    """``admit_model_call`` for the arguments of a call: estimates the input, refuses non-text input."""
    if _ACTIVE_BOUND.get() is None:
        return None
    try:
        input_tokens = estimate_input_tokens_upper_bound(args, kwargs)
    except NonTextInputError:
        raise BudgetExceededError(
            "Budget exceeded: a call with a non-text attachment cannot be bounded without a declared worst case"
        ) from None
    return admit_model_call(max_tokens, input_tokens=input_tokens, route=route)


__all__ = [
    "GuardedStream",
    "NonTextInputError",
    "activate_admission",
    "admit_call",
    "admit_cost_only_call",
    "cost_limit_active",
    "COST_ONLY_DEFAULT_OUTPUT_TOKENS",
    "deactivate_admission",
    "note_call_charged",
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
