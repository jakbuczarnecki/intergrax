# © Artur Czarnecki. All rights reserved.

"""Coded refusals of the scenario takeover. Messages say what, where and what to do."""

from __future__ import annotations

from enum import StrEnum


class TakeoverRefusalCode(StrEnum):
    UNSUPPORTED_FORMAT = "sfx.takeover.unsupported_format"
    SOURCE_CODE = "sfx.takeover.source_code"
    NOT_TEXT = "sfx.takeover.not_text"
    TOO_LARGE = "sfx.takeover.too_large"
    SCREENING_FAILED = "sfx.takeover.screening_failed"
    INVALID_SOURCE = "sfx.takeover.invalid_source"
    SOURCE_MISMATCH = "sfx.takeover.source_mismatch"


class TakeoverRefused(Exception):
    """The takeover refused the input; no record was made."""

    def __init__(self, code: TakeoverRefusalCode, message: str) -> None:
        super().__init__(f"{code.value}: {message}")
        self.code = code
