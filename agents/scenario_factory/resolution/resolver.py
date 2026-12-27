# © Artur Czarnecki. All rights reserved.

"""Deterministic closed-world resolution of a specification (CON-03 to CON-04).

The capability universe is the platform's federated capability catalog snapshot; SFX keeps
no catalog. A requirement resolves only through a declared claim that names an exact catalog
identity. Nothing is matched by text or similarity: what is not found is a stated gap, classed
with the UCA ``DiscoveryCompletionOutcome`` vocabulary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from intergrax.capability_catalog.snapshot import CapabilityCatalogSnapshot
from intergrax.contracts.capability_catalog.capability_gap import CapabilityGap
from intergrax.contracts.capability_catalog.discovery_completion import (
    DiscoveryCompletion,
    DiscoveryCompletionOutcome,
    build_discovery_completion,
)
from intergrax.contracts.capability_catalog.identity_key import CapabilityIdentityKey
from intergrax.contracts.capability_catalog.kind import CapabilityKind
from pydantic import model_validator

from ..canonical import canonical_digest
from ..contracts import (
    ID_PATTERN,
    BusinessScenarioSpecification,
    CapabilityResolution,
    CapabilityResolutionReport,
    Identifier,
    InventoryRef,
    PrincipalRef,
    SfxContractModel,
)
from .errors import ResolutionError

_REUSING = ("REUSE_AS_IS", "REUSE_WITH_CONFIGURATION", "EXTEND")
ClaimedResolution = Literal["REUSE_AS_IS", "REUSE_WITH_CONFIGURATION", "EXTEND", "NEW_REQUIRED"]


class CatalogSnapshotSource(Protocol):
    """Satisfied by ``FederatedCapabilityCatalog`` of the platform."""

    def snapshot(self) -> CapabilityCatalogSnapshot: ...


class CapabilityClaim(SfxContractModel):
    """Declared proposal that one requirement is served by one exact catalog capability.

    ``NEW_REQUIRED`` without a capability declares scenario-specific code to be built.
    """

    requirement_id: Identifier
    resolution: ClaimedResolution
    kind: CapabilityKind | None = None
    logical_id: str | None = None
    source_id: str | None = None
    evidence_ref: Identifier | None = None

    @model_validator(mode="after")
    def _shape(self) -> CapabilityClaim:
        named = self.kind is not None and self.logical_id is not None
        if (self.kind is None) != (self.logical_id is None):
            raise ValueError("kind and logical_id belong together")
        if self.resolution in _REUSING and not named:
            raise ValueError("a reuse claim must name a catalog capability")
        if self.resolution == "NEW_REQUIRED" and (named or self.source_id is not None):
            raise ValueError("NEW_REQUIRED names no existing capability")
        return self


@dataclass(frozen=True, slots=True)
class ResolutionGap:
    """One unresolved requirement with its UCA gap class."""

    requirement_id: str
    outcome: DiscoveryCompletionOutcome
    capability_gap: CapabilityGap | None
    """Set only when absence is proven (``MISSING_CAPABILITY`` over a complete federation)."""


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    report: CapabilityResolutionReport
    gaps: tuple[ResolutionGap, ...]


def specification_requirement_ids(spec: BusinessScenarioSpecification) -> tuple[str, ...]:
    """Every requirement of the specification, sorted; duplicate ids are refused."""
    ids = [
        *(rule.rule_id for rule in spec.business_rules),
        *(point.decision_id for point in spec.decision_points),
        *(item.integration_id for item in spec.integrations_required),
        *(item.input_id for item in spec.inputs),
        *(item.output_id for item in spec.outputs),
        *(item.criterion_id for item in spec.acceptance_criteria),
    ]
    if spec.non_functional.latency_p95_target_ms is not None:
        ids.append("nfr:latency")
    if spec.non_functional.volume_per_day is not None:
        ids.append("nfr:volume")
    if len(ids) != len(set(ids)):
        raise ResolutionError(
            "requirement ids are not unique across the specification",
            code="sfx.resolution.ambiguous_requirement_id",
        )
    return tuple(sorted(ids))


def catalog_inventory_ref(snapshot: CapabilityCatalogSnapshot) -> InventoryRef:
    """Pin of the exact catalog view the report was resolved against."""
    return InventoryRef(
        inventory_version=snapshot.schema_version,
        inventory_digest=canonical_digest(snapshot.model_dump(mode="json")),
    )


def _claims_by_requirement(
    claims: tuple[CapabilityClaim, ...], requirement_ids: tuple[str, ...]
) -> dict[str, CapabilityClaim]:
    by_id: dict[str, CapabilityClaim] = {}
    for claim in claims:
        if claim.requirement_id in by_id:
            raise ResolutionError(
                f"two claims for requirement {claim.requirement_id!r}",
                code="sfx.resolution.duplicate_claim",
            )
        if claim.requirement_id not in requirement_ids:
            raise ResolutionError(
                f"claim for unknown requirement {claim.requirement_id!r}",
                code="sfx.resolution.unknown_requirement",
            )
        by_id[claim.requirement_id] = claim
    return by_id


def _completion(
    requirement_id: str,
    claim: CapabilityClaim | None,
    snapshot: CapabilityCatalogSnapshot,
    *,
    correlation_id: str,
    created_at: datetime,
) -> tuple[DiscoveryCompletion, tuple[CapabilityIdentityKey, ...]]:
    matches: tuple[CapabilityIdentityKey, ...] = ()
    if claim is not None:
        matches = tuple(
            CapabilityIdentityKey.from_discovery_identity(entry.identity)
            for entry in snapshot.entries
            if entry.identity.kind is claim.kind
            and entry.identity.logical.logical_id == claim.logical_id
            and claim.source_id in (None, entry.identity.source.source_id)
        )
    completeness = snapshot.federation_completeness
    completion = build_discovery_completion(
        need_id=requirement_id,
        discovery_correlation_id=correlation_id,
        federation_completeness=completeness,
        created_at=created_at,
        suitable_catalog_allowed_keys=matches,
        conflict=len(matches) > 1,
    )
    return completion, matches


def _gap(
    requirement_id: str,
    outcome: DiscoveryCompletionOutcome,
    reason: str,
    completion: DiscoveryCompletion | None,
) -> tuple[CapabilityResolution, ResolutionGap]:
    proven = (
        CapabilityGap.from_discovery_completion(completion)
        if completion is not None and outcome is DiscoveryCompletionOutcome.MISSING_CAPABILITY
        else None
    )
    row = CapabilityResolution(
        requirement_id=requirement_id,
        capability_id=None,
        resolution="UNRESOLVED",
        rationale=f"gap[{outcome.value}]: {reason}",
        evidence_ref=None,
    )
    return row, ResolutionGap(requirement_id, outcome, proven)


def resolve_capabilities(
    specification: BusinessScenarioSpecification,
    claims: tuple[CapabilityClaim, ...],
    catalog: CatalogSnapshotSource,
    *,
    artifact_id: str,
    version: int,
    created_at: datetime,
    created_by: PrincipalRef,
) -> ResolutionResult:
    """Resolve every requirement; the same inputs in any order give the same report digest."""
    specification.verify_digest()
    requirement_ids = specification_requirement_ids(specification)
    by_id = _claims_by_requirement(claims, requirement_ids)
    snapshot = catalog.snapshot()
    correlation_id = f"sfx-resolve:{specification.canonical_digest}"

    rows: list[CapabilityResolution] = []
    gaps: list[ResolutionGap] = []
    for requirement_id in requirement_ids:
        claim = by_id.get(requirement_id)
        if claim is None:
            # Nothing was searched, so absence is not proven: INCOMPLETE, never MISSING.
            row, gap = _gap(
                requirement_id,
                DiscoveryCompletionOutcome.INCOMPLETE,
                "no capability claim was declared; nothing is assumed",
                None,
            )
        elif claim.kind is None:
            row, gap = (
                CapabilityResolution(
                    requirement_id=requirement_id,
                    capability_id=None,
                    resolution="NEW_REQUIRED",
                    rationale="declared as scenario-specific code to be built; not reuse",
                    evidence_ref=claim.evidence_ref,
                ),
                None,
            )
        else:
            completion, matches = _completion(
                requirement_id,
                claim,
                snapshot,
                correlation_id=correlation_id,
                created_at=created_at,
            )
            named = f"{claim.kind.value}:{claim.logical_id}"
            if completion.outcome is not DiscoveryCompletionOutcome.REALIZATION_REQUIRED:
                reason = {
                    DiscoveryCompletionOutcome.CONFLICT: "is offered by several sources",
                    DiscoveryCompletionOutcome.MISSING_CAPABILITY: "is not in the catalog",
                }.get(completion.outcome, "cannot be proven absent over a partial catalog")
                row, gap = _gap(requirement_id, completion.outcome, f"{named} {reason}", completion)
            else:
                key = matches[0]
                capability_id = f"{key.kind.value}:{key.source_id}:{key.logical_id}"
                if len(capability_id) > 256 or not re.match(ID_PATTERN, capability_id):
                    row, gap = _gap(
                        requirement_id,
                        DiscoveryCompletionOutcome.UNAVAILABLE,
                        f"{named} has an identity that SFX contracts cannot carry",
                        None,
                    )
                else:
                    row, gap = (
                        CapabilityResolution(
                            requirement_id=requirement_id,
                            capability_id=capability_id,
                            resolution=claim.resolution,
                            rationale=f"catalog entry {capability_id} exists",
                            evidence_ref=claim.evidence_ref,
                        ),
                        None,
                    )
        rows.append(row)
        if gap is not None:
            gaps.append(gap)

    report = CapabilityResolutionReport.sealed(
        tenant_id=specification.tenant_id,
        workspace_id=specification.workspace_id,
        work_item_id=specification.work_item_id,
        scenario_id=specification.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        specification_ref=specification.artifact_ref(),
        inventory_ref=catalog_inventory_ref(snapshot),
        resolutions=tuple(rows),
        unresolved_count=len(gaps),
    )
    return ResolutionResult(report=report, gaps=tuple(gaps))
