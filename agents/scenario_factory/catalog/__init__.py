# © Artur Czarnecki. All rights reserved.

"""Scenario catalog sidecar and reuse by clone (ADR-SFX-005, SFS-W4-05)."""

from __future__ import annotations

from .errors import CatalogError
from .operations import (
    CATALOG_OPERATIONS,
    CatalogListPackageRequest,
    CatalogListRequest,
    CatalogLookupRequest,
    CatalogSetStateRequest,
    ScenarioCloneRequest,
    catalog_handlers,
)
from .reuse import ClonedScenario, ScenarioCloneLineage, ScenarioReuse
from .service import CATALOG_WORK_ITEM, ScenarioCatalog

__all__ = [
    "CATALOG_OPERATIONS",
    "CATALOG_WORK_ITEM",
    "CatalogError",
    "CatalogListPackageRequest",
    "CatalogListRequest",
    "CatalogLookupRequest",
    "CatalogSetStateRequest",
    "ClonedScenario",
    "ScenarioCatalog",
    "ScenarioCloneLineage",
    "ScenarioCloneRequest",
    "ScenarioReuse",
    "catalog_handlers",
]
