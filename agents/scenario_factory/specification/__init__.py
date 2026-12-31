# © Artur Czarnecki. All rights reserved.

"""Specification author and deterministic validator of CON-03 (SFS-W1-05)."""

from .author import EDITABLE_FIELDS, compose_specification, draft_specification
from .notices import specification_notices
from .validator import (
    SpecificationInvalidError,
    ValidationIssue,
    require_valid_specification,
    validate_specification,
)

__all__ = [
    "EDITABLE_FIELDS",
    "SpecificationInvalidError",
    "ValidationIssue",
    "compose_specification",
    "draft_specification",
    "require_valid_specification",
    "specification_notices",
    "validate_specification",
]
