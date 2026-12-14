# © Artur Czarnecki. All rights reserved.

"""Frozen dataclass exceptions that the interpreter and contextlib can still annotate.

``contextlib.contextmanager`` / ``asynccontextmanager`` assign ``exc.__traceback__`` from Python code
when an exception crosses them. ``@dataclass(frozen=True)`` refuses every attribute assignment on the
exact class, so the caller would receive ``dataclasses.FrozenInstanceError`` instead of the exception.
``interpreter_settable`` keeps the declared fields immutable and hashable and lets only the
interpreter-owned attributes through.
"""

from __future__ import annotations

from types import TracebackType

# What the interpreter-owned attributes hold: __traceback__, __context__ and __cause__, __suppress_context__, __notes__.
type InterpreterOwnedValue = TracebackType | BaseException | bool | list[str] | None

INTERPRETER_OWNED_EXCEPTION_ATTRIBUTES: frozenset[str] = frozenset(
    {"__traceback__", "__context__", "__cause__", "__suppress_context__", "__notes__"},
)


def interpreter_settable[ExcT: type[BaseException]](cls: ExcT) -> ExcT:
    """Class decorator, applied above ``@dataclass(frozen=True)``: allow interpreter-owned attributes."""
    frozen_setattr = cls.__setattr__
    frozen_delattr = cls.__delattr__

    def __setattr__(self: BaseException, name: str, value: InterpreterOwnedValue) -> None:
        if name in INTERPRETER_OWNED_EXCEPTION_ATTRIBUTES:
            BaseException.__setattr__(self, name, value)
            return
        frozen_setattr(self, name, value)

    def __delattr__(self: BaseException, name: str) -> None:
        if name in INTERPRETER_OWNED_EXCEPTION_ATTRIBUTES:
            BaseException.__delattr__(self, name)
            return
        frozen_delattr(self, name)

    type.__setattr__(cls, "__setattr__", __setattr__)
    type.__setattr__(cls, "__delattr__", __delattr__)
    return cls


__all__ = ["INTERPRETER_OWNED_EXCEPTION_ATTRIBUTES", "interpreter_settable"]
