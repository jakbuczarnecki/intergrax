# © Artur Czarnecki. All rights reserved.

"""Typed refusals and stable failure codes of the engineering job lifecycle."""

from __future__ import annotations

EFFECT_UNCERTAIN = "sfx.job.effect_uncertain"
ATTEMPT_FAILED = "sfx.job.attempt_failed"
# The suffix is the value of the platform ``DeadLetterReason`` (ADR-SFX-002 OQ-002-5).
DEAD_LETTER_PREFIX = "sfx.job."


class SfxJobConfigurationError(RuntimeError):
    """The job service was composed with a store that cannot exclude a second worker."""

    code = "sfx.job.configuration"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.code}: {message}")
