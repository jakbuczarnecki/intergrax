# © Artur Czarnecki. All rights reserved.

"""Coded refusals of proposing and applying a semantic mapping (SFP-S7-05)."""

from __future__ import annotations

from enum import StrEnum


class MappingRefusalCode(StrEnum):
    UNAPPROVED = "sfx.mapping.unapproved"
    MODEL_MISMATCH = "sfx.mapping.model_mismatch"
    SCHEMA_DRIFT = "sfx.mapping.schema_drift"
    INCOMPLETE = "sfx.mapping.required_field_unmapped"
    VALUE_INVALID = "sfx.mapping.value_invalid"


class MappingRefused(Exception):
    """The run stops: nothing is mapped. ``differences`` names every difference found."""

    def __init__(self, code: MappingRefusalCode, message: str, differences: tuple[str, ...] = ()) -> None:
        super().__init__(f"{code.value}: {message}" + "".join(f"\n- {item}" for item in differences))
        self.code = code
        self.differences = differences
