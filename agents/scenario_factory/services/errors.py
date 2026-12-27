# © Artur Czarnecki. All rights reserved.

"""The one typed ``sfx.error`` that every door renders (ADR-SFX-004, PC-2)."""

from __future__ import annotations


class SfxError(Exception):
    """A refusal or failure of an SFX operation, identified by a stable ``sfx.*`` code."""

    def __init__(self, code: str, message: str, *, pointer: str = "") -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.pointer = pointer

    def payload(self) -> dict[str, str]:
        """Door-independent rendering: ``code``, JSON ``pointer`` and ``message``."""
        return {"code": self.code, "message": self.message, "pointer": self.pointer}


class SfxPolicyError(SfxError):
    """An authorization refusal: the request asks for more than it may have."""
