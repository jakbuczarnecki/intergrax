# © Artur Czarnecki. All rights reserved.

"""Typed refusals of the mission driver and its operations; every one fails closed."""

from __future__ import annotations

from ..services.errors import SfxError


class MissionRefused(SfxError):
    """The mission may not be started, driven or controlled; nothing was changed."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(f"sfx.mission.{reason}", message)
        self.reason = reason
