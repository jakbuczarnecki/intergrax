# © Artur Czarnecki. All rights reserved.

"""Delegated engineering intents under a grant (SFS-W3-03); off and fail-closed by default."""

from __future__ import annotations

from .adapter import DelegatedEngineeringAdapter, DelegatedSubmitSettings, MissionReader
from .derivation import derive_delegated_intent, require_grant_scope, require_sendable
from .errors import DelegationDisabled, DelegationScopeRefused, GrantRefused, SefGrantValidationMissing
from .grant import (
    DelegationGrantAuthority,
    DelegationGrantView,
    GrantConsumption,
    GrantOutcome,
    SefGrantAcceptance,
    SefGrantValidationCapability,
)

__all__ = [
    "DelegatedEngineeringAdapter",
    "DelegatedSubmitSettings",
    "DelegationDisabled",
    "DelegationGrantAuthority",
    "DelegationGrantView",
    "DelegationScopeRefused",
    "GrantConsumption",
    "GrantOutcome",
    "GrantRefused",
    "MissionReader",
    "SefGrantAcceptance",
    "SefGrantValidationCapability",
    "SefGrantValidationMissing",
    "derive_delegated_intent",
    "require_grant_scope",
    "require_sendable",
]
