# © Artur Czarnecki. All rights reserved.

"""Closed-world capability resolution over the federated capability catalog."""

from __future__ import annotations

from .errors import ResolutionError
from .resolver import (
    CapabilityClaim,
    CatalogSnapshotSource,
    ResolutionGap,
    ResolutionResult,
    catalog_inventory_ref,
    resolve_capabilities,
    specification_requirement_ids,
)

__all__ = [
    "CapabilityClaim",
    "CatalogSnapshotSource",
    "ResolutionError",
    "ResolutionGap",
    "ResolutionResult",
    "catalog_inventory_ref",
    "resolve_capabilities",
    "specification_requirement_ids",
]
