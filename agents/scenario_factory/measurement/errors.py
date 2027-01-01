# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of the measurement plan and of a launch without one."""

from __future__ import annotations


class MeasurementRefused(ValueError):
    """``code`` is stable; the message says what is wrong, where, and what to do."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
