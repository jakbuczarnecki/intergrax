# © Artur Czarnecki. All rights reserved.

"""Typed refusal of capability resolution."""

from __future__ import annotations


class ResolutionError(ValueError):
    """Resolution refused (fail closed). ``code`` is stable and safe to log."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code
