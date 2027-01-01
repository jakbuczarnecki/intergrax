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
    EXPORT_SCREENING = "sfx.intake.export_screening"
    EXPORT_MALFORMED = "sfx.intake.export_malformed"
    EXPORT_UNSUPPORTED = "sfx.intake.export_unsupported"
    EXPORT_LIMIT = "sfx.intake.export_limit"
    EXPORT_TOTALS = "sfx.intake.export_totals"
    PARSER_UNAVAILABLE = "sfx.intake.parser_unavailable"


class IntakeRefused(Exception):
    """Intake refused the request; nothing was released."""

    def __init__(self, code: IntakeRefusalCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code


class ExportRefused(IntakeRefused):
    """An export cannot be read: what is wrong, where, and what to do. Nothing is imported."""

    def __init__(self, code: IntakeRefusalCode, *, what: str, place: str, action: str) -> None:
        super().__init__(code, f"{what} at {place}; {action}")
        self.place = place
