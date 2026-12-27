# © Artur Czarnecki. All rights reserved.

"""Typed refusals of blueprint composition and approval."""

from __future__ import annotations


class BlueprintError(ValueError):
    """Composition refused (fail closed). ``code`` is stable and safe to log."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


class ApprovalError(BlueprintError):
    """Approval refused or not valid."""
