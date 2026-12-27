# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the autonomy envelope; every one fails closed."""

from __future__ import annotations

from ..services.errors import SfxError


class AutonomyRefused(SfxError):
    """A grant operation or a use under a grant is refused."""

    def __init__(self, reason: str, message: str, *, pointer: str = "") -> None:
        super().__init__(f"sfx.autonomy.{reason}", message, pointer=pointer)
        self.reason = reason
