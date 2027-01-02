# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of the customer map; nothing is written when one is raised."""

from __future__ import annotations


class CustomerMapRefused(ValueError):
    """``code`` is stable; the message says what is wrong, where and what to do."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def refused(code: str, message: str) -> CustomerMapRefused:
    return CustomerMapRefused(f"sfx.map.{code}", message)
