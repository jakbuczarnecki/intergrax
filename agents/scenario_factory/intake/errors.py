# © Artur Czarnecki. All rights reserved.

"""Typed refusals of source intake. Messages never carry submitted values."""

from __future__ import annotations

from enum import StrEnum


class IntakeRefusalCode(StrEnum):
    TENANT_MISMATCH = "sfx.intake.tenant_mismatch"
    NOT_SYNTHETIC = "sfx.intake.not_synthetic"
    PROCESSING_MISSING = "sfx.intake.processing_missing"
    PROCESSING_INVALID = "sfx.intake.processing_invalid"
    PROCESSING_EXPIRED = "sfx.intake.processing_expired"
    PROCESSING_SCOPE = "sfx.intake.processing_scope"
    PROCESSING_CLOSED = "sfx.intake.processing_closed"
    CUSTOMER_INTAKE_UNAVAILABLE = "sfx.intake.customer_intake_unavailable"
    DELETION_UNPROVEN = "sfx.intake.deletion_unproven"
    CLASSIFICATION = "sfx.intake.classification"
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
    REPLICA_SOURCE_INVALID = "sfx.replica.source_invalid"
    REPLICA_SOURCE_TOO_SMALL = "sfx.replica.source_too_small"
    REPLICA_SOURCE_TOO_RARE = "sfx.replica.source_too_rare"
    REPLICA_DISCLOSURE = "sfx.replica.disclosure"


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
