# © Artur Czarnecki. All rights reserved.

"""Building a ``SystemInventory`` against the platform capability catalog (SFP-S9-01).

A system is matched only through a declared claim that names an exact catalog identity, the
operations it serves and the evidence why it serves them. The names of the system, of its
product and of a catalog entry are never compared: a system without a claim is a stated gap.
A system reachable only as an MCP server or as an automation platform is an unsupported gap until
the platform delivers a client for that channel (``channel_support``).
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated

from intergrax.contracts.capability_catalog.discovery_completion import (
    DiscoveryCompletionOutcome,
    build_discovery_completion,
)
from intergrax.contracts.capability_catalog.identity_key import CapabilityIdentityKey
from intergrax.contracts.capability_catalog.kind import CapabilityKind

from ..contracts import (
    ID_PATTERN,
    BusinessScenarioSpecification,
    Identifier,
    PrincipalRef,
    SfxContractModel,
)
from ..contracts.base import NonEmptyArrayOf, bounded, sorted_set
from .channel_support import PlatformChannelClient, split_by_support, unsupported_gap
from .errors import ResolutionError
from .inventory import (
    AccessChannel,
    ClosingRoute,
    DataSet,
    GapClass,
    InventorySystem,
    MatchedProvider,
    SystemGap,
    SystemInventory,
    SystemOperation,
)
from .resolver import CatalogSnapshotSource, catalog_inventory_ref


class CustomerSystem(SfxContractModel):
    """One system of the customer as a person or an intake declared it."""

    system_id: Identifier
    name: Annotated[str, bounded(200)]
    product: Annotated[str, bounded(200)]
    reached_through: AccessChannel = "DIRECT"
    integration_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    data: Annotated[NonEmptyArrayOf[DataSet], sorted_set("data_id")]
    operations: Annotated[NonEmptyArrayOf[SystemOperation], sorted_set("operation_id")]


class ProviderClaim(SfxContractModel):
    """Declared proposal that one exact catalog capability serves operations of one system."""

    system_id: Identifier
    operation_ids: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    kind: CapabilityKind
    logical_id: Annotated[str, bounded(256)]
    source_id: Annotated[str, bounded(256)] | None = None
    evidence_ref: Identifier


_ROUTES: dict[DiscoveryCompletionOutcome, tuple[GapClass, ClosingRoute]] = {
    DiscoveryCompletionOutcome.MISSING_CAPABILITY: ("missing_capability", "ACQUIRE_CAPABILITY"),
    DiscoveryCompletionOutcome.CONFLICT: ("conflict", "SELECT_SOURCE"),
    DiscoveryCompletionOutcome.INCOMPLETE: ("incomplete", "RESTORE_CATALOG_SOURCES"),
}


def _refuse(code: str, message: str) -> ResolutionError:
    return ResolutionError(message, code=f"sfx.resolution.{code}")


def _check_inputs(
    specification: BusinessScenarioSpecification,
    systems: tuple[CustomerSystem, ...],
    claims: tuple[ProviderClaim, ...],
) -> None:
    if not systems:
        raise _refuse("no_systems", "no customer system was declared; list the systems of the scenario")
    by_id = {system.system_id: system for system in systems}
    if len(by_id) != len(systems):
        raise _refuse("duplicate_system", "two systems share one system_id; give each system its own id")
    required = {item.integration_id for item in specification.integrations_required}
    declared = {integration for system in systems for integration in system.integration_ids}
    if declared - required:
        raise _refuse("unknown_integration", f"not in the specification: {sorted(declared - required)}")
    if required - declared:
        raise _refuse("unmapped_integration", f"name the system of integration: {sorted(required - declared)}")
    claimed: set[tuple[str, str]] = set()
    for claim in claims:
        system = by_id.get(claim.system_id)
        if system is None:
            raise _refuse("unknown_system", f"claim for a system that was not declared: {claim.system_id}")
        known = {operation.operation_id for operation in system.operations}
        for operation_id in claim.operation_ids:
            if operation_id not in known:
                raise _refuse("unknown_operation", f"{claim.system_id} has no operation {operation_id}")
            if (claim.system_id, operation_id) in claimed:
                raise _refuse("duplicate_claim", f"two claims for {claim.system_id}/{operation_id}")
            claimed.add((claim.system_id, operation_id))


def _match_system(
    system: CustomerSystem,
    claims: tuple[ProviderClaim, ...],
    catalog: CatalogSnapshotSource,
    platform_clients: tuple[PlatformChannelClient, ...],
    *,
    correlation_id: str,
    created_at: datetime,
) -> InventorySystem:
    snapshot = catalog.snapshot()
    providers: dict[str, tuple[set[str], str]] = {}
    gaps: list[SystemGap] = []
    unclaimed = {operation.operation_id for operation in system.operations}
    claims, unsupported_claims = split_by_support(system.reached_through, claims, platform_clients)
    unsupported = unsupported_gap(
        system.system_id,
        system.reached_through,
        tuple(sorted(unclaimed)),
        unsupported_claims,
        platform_clients,
    )
    if unsupported is not None:
        gaps.append(unsupported)
        unclaimed -= set(unsupported.operation_ids)
    for claim in claims:
        unclaimed -= set(claim.operation_ids)
        matches = tuple(
            CapabilityIdentityKey.from_discovery_identity(entry.identity)
            for entry in snapshot.entries
            if entry.identity.kind is claim.kind
            and entry.identity.logical.logical_id == claim.logical_id
            and claim.source_id in (None, entry.identity.source.source_id)
        )
        completion = build_discovery_completion(
            need_id=f"{system.system_id}:{claim.logical_id}",
            discovery_correlation_id=correlation_id,
            federation_completeness=snapshot.federation_completeness,
            created_at=created_at,
            suitable_catalog_allowed_keys=matches,
            conflict=len(matches) > 1,
        )
        named = f"{claim.kind.value}:{claim.logical_id}"
        if completion.outcome is not DiscoveryCompletionOutcome.REALIZATION_REQUIRED:
            gap_class, route = _ROUTES.get(completion.outcome, ("unavailable", "RESTORE_CATALOG_SOURCES"))
            gaps.append(
                SystemGap(
                    operation_ids=claim.operation_ids,
                    gap_class=gap_class,
                    closing_route=route,
                    detail=f"{named} is not usable: {completion.outcome.value}",
                )
            )
            continue
        key = matches[0]
        capability_id = f"{key.kind.value}:{key.source_id}:{key.logical_id}"
        if len(capability_id) > 256 or not re.match(ID_PATTERN, capability_id):
            gaps.append(
                SystemGap(
                    operation_ids=claim.operation_ids,
                    gap_class="unavailable",
                    closing_route="REPAIR_CATALOG_IDENTITY",
                    detail=f"{named} has an identity that SFX contracts cannot carry",
                )
            )
            continue
        operations, evidence = providers.get(capability_id, (set(), claim.evidence_ref))
        providers[capability_id] = (operations | set(claim.operation_ids), evidence)
    if unclaimed:
        gaps.append(
            SystemGap(
                operation_ids=tuple(sorted(unclaimed)),
                gap_class="incomplete",
                closing_route="EXTEND_PROVIDER" if providers else "DECLARE_PROVIDER_CLAIM",
                detail="no provider claim covers these operations; nothing is matched by name",
            )
        )
    return InventorySystem(
        system_id=system.system_id,
        name=system.name,
        product=system.product,
        reached_through=system.reached_through,
        integration_ids=system.integration_ids,
        data=system.data,
        operations=system.operations,
        providers=tuple(
            MatchedProvider(capability_id=capability_id, operation_ids=tuple(sorted(ops)), evidence_ref=evidence)
            for capability_id, (ops, evidence) in sorted(providers.items())
        ),
        gaps=tuple(gaps),
    )


def build_system_inventory(
    specification: BusinessScenarioSpecification,
    systems: tuple[CustomerSystem, ...],
    claims: tuple[ProviderClaim, ...],
    catalog: CatalogSnapshotSource,
    *,
    artifact_id: str,
    version: int,
    created_at: datetime,
    created_by: PrincipalRef,
    platform_clients: tuple[PlatformChannelClient, ...] = (),
) -> SystemInventory:
    """The inventory bound to ``specification``; the same inputs in any order give the same digest."""
    specification.verify_digest()
    _check_inputs(specification, systems, claims)
    correlation_id = f"sfx-inventory:{specification.canonical_digest}"
    matched = tuple(
        _match_system(
            system,
            tuple(
                sorted(
                    (claim for claim in claims if claim.system_id == system.system_id),
                    key=lambda claim: (claim.operation_ids, claim.logical_id),
                )
            ),
            catalog,
            platform_clients,
            correlation_id=correlation_id,
            created_at=created_at,
        )
        for system in systems
    )
    return SystemInventory.sealed(
        tenant_id=specification.tenant_id,
        workspace_id=specification.workspace_id,
        work_item_id=specification.work_item_id,
        scenario_id=specification.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        specification_ref=specification.artifact_ref(),
        inventory_ref=catalog_inventory_ref(catalog.snapshot()),
        systems=matched,
        gap_count=sum(len(system.gaps) for system in matched),
    )
