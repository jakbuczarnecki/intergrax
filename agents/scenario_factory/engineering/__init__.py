# © Artur Czarnecki. All rights reserved.

"""Engineering handoff: the single port and its model-free scaffold adapter (SFS-W2-03)."""

from __future__ import annotations

from .errors import (
    ApprovalRefused,
    BlueprintRefused,
    EngineeringHandoffError,
    EngineeringModeNotSupported,
    ScaffoldFailed,
    TenantMismatch,
    WorkspacePathTooLong,
    WorkspaceRefused,
)
from .port import BlueprintApprovalSource, EngineeringHandoffPort, EngineeringHandoffResult
from .scaffold import (
    SCAFFOLD_LABEL,
    SCAFFOLD_MARKER_NAME,
    DeterministicScaffoldAdapter,
    ScaffoldHandoffResult,
    require_outside_checkout,
)
from .tree_digest import generated_tree_digest

__all__ = [
    "SCAFFOLD_LABEL",
    "SCAFFOLD_MARKER_NAME",
    "ApprovalRefused",
    "BlueprintApprovalSource",
    "BlueprintRefused",
    "DeterministicScaffoldAdapter",
    "EngineeringHandoffError",
    "EngineeringHandoffPort",
    "EngineeringHandoffResult",
    "EngineeringModeNotSupported",
    "ScaffoldFailed",
    "ScaffoldHandoffResult",
    "TenantMismatch",
    "WorkspacePathTooLong",
    "WorkspaceRefused",
    "generated_tree_digest",
    "require_outside_checkout",
]
