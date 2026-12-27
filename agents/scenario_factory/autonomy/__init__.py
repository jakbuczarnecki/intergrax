# © Artur Czarnecki. All rights reserved.

"""Autonomy envelope and grant: SFX records and enforces a human grant and never issues one."""

from __future__ import annotations

from .contracts import (
    AutonomyEnvelope,
    CostBudget,
    EffectClass,
    GrantPermit,
    GrantQuery,
    GrantRequest,
    GrantRevocation,
    GrantStatus,
    GrantUse,
    SfxGrantRecord,
    UseRequest,
)
from .enforcement import AutonomyActivation, check_use
from .errors import AutonomyRefused
from .operations import (
    AUTONOMY_OPERATIONS,
    GRANT_READ,
    GRANT_RECORD,
    GRANT_REVOKE,
    GRANT_STATUS,
    autonomy_handlers,
)
from .service import ApprovalVerifier, AutonomyGrantService

__all__ = [
    "AUTONOMY_OPERATIONS",
    "GRANT_READ",
    "GRANT_RECORD",
    "GRANT_REVOKE",
    "GRANT_STATUS",
    "ApprovalVerifier",
    "AutonomyActivation",
    "AutonomyEnvelope",
    "AutonomyGrantService",
    "AutonomyRefused",
    "CostBudget",
    "EffectClass",
    "GrantPermit",
    "GrantQuery",
    "GrantRequest",
    "GrantRevocation",
    "GrantStatus",
    "GrantUse",
    "SfxGrantRecord",
    "UseRequest",
    "autonomy_handlers",
    "check_use",
]
