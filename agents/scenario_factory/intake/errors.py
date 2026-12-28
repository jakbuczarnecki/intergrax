# © Artur Czarnecki. All rights reserved.

"""Typed refusals of source intake. Messages never carry submitted values."""

from __future__ import annotations

from enum import StrEnum


class IntakeRefusalCode(StrEnum):
    TENANT_MISMATCH = "sfx.intake.tenant_mismatch"
    NOT_SYNTHETIC = "sfx.intake.not_synthetic"
    SECRET_VALUE = "sfx.intake.secret_value"
    INVALID_SOURCE = "sfx.intake.invalid_source"
    SIZE_LIMIT = "sfx.intake.size_limit"
    NOT_RELEASED = "sfx.intake.not_released"
    STORAGE_INTEGRITY = "sfx.intake.storage_integrity"
    NOT_FIXTURE_USE = "sfx.intake.use_not_fixture"
    SOURCE_CHANGED = "sfx.intake.source_changed"


class IntakeRefused(Exception):
    """Intake refused the request; nothing was released."""

    def __init__(self, code: IntakeRefusalCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
