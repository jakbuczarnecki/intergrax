# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the Reconciliation family; every one fails closed."""

from __future__ import annotations


class ReconciliationError(ValueError):
    """A case, set or family request refused; ``code`` is stable and safe to log."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def refused(code: str, message: str) -> ReconciliationError:
    return ReconciliationError(message, code=f"sfx.reconciliation.{code}")
