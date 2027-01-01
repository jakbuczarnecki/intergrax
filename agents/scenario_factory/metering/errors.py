# © Artur Czarnecki. All rights reserved.

"""Typed refusals of usage metering; ``code`` is stable and safe to log."""

from __future__ import annotations


class MeteringRefused(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
