# © Artur Czarnecki. All rights reserved.

"""REF-1 specification and catalog fixtures (test data and test doubles only)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from intergrax.capability_catalog import CapabilityCatalogEntry
from intergrax.capability_catalog.federation import FederatedCapabilityCatalog
from intergrax.contracts.capability_catalog import (
    CapabilityDiscoveryIdentity,
    CapabilityKind,
    CapabilityLogicalIdentity,
    CapabilityProvenance,
    CapabilitySourceIdentity,
    CapabilitySourceKind,
)

from agents.scenario_factory import contracts as c
from agents.scenario_factory.resolution import CapabilityClaim, ResolutionResult, resolve_capabilities
from agents.scenario_factory.resolution.resolver import ClaimedResolution
from agents.scenario_factory.tests.ref1_fixtures import build

NOW = datetime(2026, 1, 15, 9, 30, tzinfo=UTC)
AUTHOR = c.PrincipalRef(principal_id="user-author", actor_kind="HUMAN")
LOGICAL_IDS = ("erp.read_orders", "rules.vat_check", "documents.extract")


class StaticSource:
    """Test double of one catalog source."""

    def __init__(self, source_id: str, logical_ids: tuple[str, ...]) -> None:
        self.source_id = source_id
        source = CapabilitySourceIdentity(source_id=source_id, source_kind=CapabilitySourceKind.BUILTIN)
        self._entries = tuple(
            CapabilityCatalogEntry(
                identity=CapabilityDiscoveryIdentity(
                    kind=CapabilityKind.TOOL,
                    source=source,
                    logical=CapabilityLogicalIdentity(kind=CapabilityKind.TOOL, logical_id=logical_id),
                ),
                provenance=CapabilityProvenance(source=source),
                display_label=logical_id,
            )
            for logical_id in logical_ids
        )

    def read_entries(self) -> tuple[CapabilityCatalogEntry, ...]:
        return self._entries


def catalog(logical_ids: tuple[str, ...] = LOGICAL_IDS) -> FederatedCapabilityCatalog:
    return FederatedCapabilityCatalog((StaticSource("tools.ref1", logical_ids),))


def specification(**overrides: Any) -> c.BusinessScenarioSpecification:
    record = build(c.BusinessScenarioSpecification, **{"created_by": AUTHOR, **overrides})
    assert isinstance(record, c.BusinessScenarioSpecification)
    return record


def claim(requirement_id: str, logical_id: str, resolution: ClaimedResolution = "REUSE_AS_IS") -> CapabilityClaim:
    return CapabilityClaim(
        requirement_id=requirement_id,
        resolution=resolution,
        kind=CapabilityKind.TOOL,
        logical_id=logical_id,
    )


def claims() -> tuple[CapabilityClaim, ...]:
    return (
        claim("erp", "erp.read_orders", "REUSE_WITH_CONFIGURATION"),
        claim("vat", "rules.vat_check"),
        claim("invoice", "documents.extract", "EXTEND"),
        claim("REF1-O-02", "invoices.duplicate_guard"),
        CapabilityClaim(requirement_id="decision", resolution="NEW_REQUIRED"),
    )


def resolve(
    spec: c.BusinessScenarioSpecification,
    declared: tuple[CapabilityClaim, ...] | None = None,
    source: FederatedCapabilityCatalog | None = None,
) -> ResolutionResult:
    return resolve_capabilities(
        spec,
        claims() if declared is None else declared,
        source or catalog(),
        artifact_id="resolution-1",
        version=1,
        created_at=NOW,
        created_by=AUTHOR,
    )
