# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of the customer domain model; nothing is written when one is raised."""

from __future__ import annotations


class CustomerModelRefused(ValueError):
    """``code`` is stable; the message says what is wrong, where, and what to do."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
