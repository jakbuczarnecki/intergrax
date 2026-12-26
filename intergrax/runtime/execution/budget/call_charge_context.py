# © Artur Czarnecki. All rights reserved.

"""Context of the model call in progress, shared by the call bound and the usage consumption (AHS-W5-01).

A leaf module: it imports nothing from the budget package, so the governed consumption helpers
(``consumption``) and the per-call token bound (``call_bound``) both import it at the top without a cycle.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Protocol


class CallChargeSink(Protocol):
    """The call in progress: told how many tokens the provider usage already charged to the ledger."""

    @property
    def route(self) -> tuple[str, str] | None: ...

    def note_charged(self, tokens: int) -> None: ...

    def note_cost_charged(self, micros: int) -> None: ...


_ACTIVE_ADMISSION: ContextVar[CallChargeSink | None] = ContextVar("igx_call_active_admission", default=None)


def activate_admission(admission: CallChargeSink) -> Token[CallChargeSink | None]:
    return _ACTIVE_ADMISSION.set(admission)


def deactivate_admission(token: Token[CallChargeSink | None]) -> None:
    _ACTIVE_ADMISSION.reset(token)


def note_call_charged(tokens: int) -> None:
    """Called when provider usage is charged to the ledger: credit the call in progress, if any."""
    admission = _ACTIVE_ADMISSION.get()
    if admission is not None:
        admission.note_charged(tokens)


def note_call_cost_charged(micros: int) -> None:
    """Called when the price of provider usage is charged: credit the call in progress, if any."""
    admission = _ACTIVE_ADMISSION.get()
    if admission is not None:
        admission.note_cost_charged(micros)


def active_call_route() -> tuple[str, str] | None:
    """(provider slug, model id) of the admitted call in progress, when known."""
    admission = _ACTIVE_ADMISSION.get()
    return None if admission is None else admission.route


__all__ = [
    "CallChargeSink",
    "activate_admission",
    "active_call_route",
    "deactivate_admission",
    "note_call_charged",
    "note_call_cost_charged",
]
