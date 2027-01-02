# © Artur Czarnecki. All rights reserved.

"""Refusal of a hand-over (SFP-S16-04)."""

from __future__ import annotations


class HandoverRefused(Exception):
    """``code`` is stable; the message says what is wrong, where and what to do."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
