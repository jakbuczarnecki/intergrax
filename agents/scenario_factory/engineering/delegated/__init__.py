# © Artur Czarnecki. All rights reserved.

"""Delegated engineering intents under a grant (SFS-W3-03); off and fail-closed by default."""

from __future__ import annotations

from .adapter import (
    DelegatedEngineeringAdapter,
    DelegatedSubmitSettings,
    DelegatedUse,
    MissionReader,
    delegated_use_id,
)
from .derivation import derive_delegated_intent, require_grant_scope, require_sendable
from .errors import DelegationDisabled, DelegationScopeRefused, GrantRefused, SefGrantValidationMissing
from .grant import DelegationGrants, SefGrantAcceptance, SefGrantValidationCapability

__all__ = [
    "DelegatedEngineeringAdapter",
    "DelegatedSubmitSettings",
    "DelegatedUse",
    "DelegationDisabled",
    "DelegationGrants",
    "DelegationScopeRefused",
    "GrantRefused",
    "MissionReader",
    "SefGrantAcceptance",
    "SefGrantValidationCapability",
    "SefGrantValidationMissing",
    "delegated_use_id",
    "derive_delegated_intent",
    "require_grant_scope",
    "require_sendable",
]
