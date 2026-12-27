# © Artur Czarnecki. All rights reserved.

"""Typed fail-closed refusals of reporting and packaging; ``code`` is stable."""

from __future__ import annotations


class ReportingError(ValueError):
    """A report or package operation was refused."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class ReportInputRefused(ReportingError):
    """A record is missing, foreign, tampered or does not agree with another record."""


class UntraceableFact(ReportingError):
    """A fact has no resolvable evidence, so it is not reported."""


class PackageExportRefused(ReportingError):
    """The portable package would leak, carry sealed content or be inconsistent."""
