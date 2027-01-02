# © Artur Czarnecki. All rights reserved.

"""One coded refusal of the operator's commands."""

from __future__ import annotations


class OperationRefused(Exception):
    """``code`` is stable; the message says what is wrong and what to do, never a secret."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
