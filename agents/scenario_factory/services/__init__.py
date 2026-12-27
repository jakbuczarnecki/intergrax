# © Artur Czarnecki. All rights reserved.

"""Scenario Factory service layer: the only path from a door to SFX semantics."""

from __future__ import annotations

from .artifacts import MAX_INPUT_BYTES
from .catalog import CORE_CATALOG, SFX_API_VERSION, OperationCatalog, SfxOperation
from .errors import SfxError, SfxPolicyError
from .layer import OperationHandler, SfxResult, SfxServiceLayer
from .policy import (
    LEVELS,
    CredentialKind,
    Mode,
    SfxRequestContext,
    authorize,
    effective_ceiling,
    offline_context,
)

__all__ = [
    "CORE_CATALOG",
    "LEVELS",
    "MAX_INPUT_BYTES",
    "SFX_API_VERSION",
    "CredentialKind",
    "Mode",
    "OperationCatalog",
    "OperationHandler",
    "SfxError",
    "SfxOperation",
    "SfxPolicyError",
    "SfxRequestContext",
    "SfxResult",
    "SfxServiceLayer",
    "authorize",
    "effective_ceiling",
    "offline_context",
]
