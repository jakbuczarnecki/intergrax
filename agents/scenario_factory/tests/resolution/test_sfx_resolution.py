# © Artur Czarnecki. All rights reserved.

"""SFS-W1-06: REF-1 closed-world resolution [SFX-P7-01, SFX-P7-02]."""

from __future__ import annotations

import pytest
from intergrax.contracts.capability_catalog.discovery_completion import DiscoveryCompletionOutcome

from agents.scenario_factory.resolution import CapabilityClaim, ResolutionError
from agents.scenario_factory.tests.resolution.support import (
    catalog,
    claim,
    claims,
    resolve,
    specification,
)

pytestmark = pytest.mark.unit


def test_ref1_golden_resolution_states_every_gap() -> None:
    result = resolve(specification())
    rows = {r.requirement_id: (r.resolution, r.capability_id) for r in result.report.resolutions}
    assert rows == {
        "REF1-O-02": ("UNRESOLVED", None),
        "decision": ("NEW_REQUIRED", None),
        "erp": ("REUSE_WITH_CONFIGURATION", "tool:tools.ref1:erp.read_orders"),
        "invoice": ("EXTEND", "tool:tools.ref1:documents.extract"),
        "nfr:latency": ("UNRESOLVED", None),
        "unknown-po": ("UNRESOLVED", None),
        "vat": ("REUSE_AS_IS", "tool:tools.ref1:rules.vat_check"),
    }
    assert {g.requirement_id: g.outcome for g in result.gaps} == {
        "REF1-O-02": DiscoveryCompletionOutcome.MISSING_CAPABILITY,
        "nfr:latency": DiscoveryCompletionOutcome.INCOMPLETE,
        "unknown-po": DiscoveryCompletionOutcome.INCOMPLETE,
    }
    assert result.report.unresolved_count == 3
    proven = [g for g in result.gaps if g.capability_gap is not None]
    assert [g.requirement_id for g in proven] == ["REF1-O-02"]


def test_report_digest_is_independent_of_claim_and_catalog_order() -> None:
    spec = specification()
    first = resolve(spec)
    second = resolve(
        spec,
        tuple(reversed(claims())),
        catalog(("documents.extract", "rules.vat_check", "erp.read_orders")[::-1]),
    )
    assert first.report.canonical_digest == second.report.canonical_digest


def test_a_capability_offered_by_two_sources_is_a_conflict_not_a_pick() -> None:
    from intergrax.capability_catalog.federation import FederatedCapabilityCatalog

    from agents.scenario_factory.tests.resolution.support import StaticSource

    both = FederatedCapabilityCatalog(
        (StaticSource("a", ("rules.vat_check",)), StaticSource("b", ("rules.vat_check",)))
    )
    result = resolve(specification(), (claim("vat", "rules.vat_check"),), both)
    gap = next(g for g in result.gaps if g.requirement_id == "vat")
    assert gap.outcome is DiscoveryCompletionOutcome.CONFLICT


@pytest.mark.parametrize(
    "declared",
    [
        (claim("vat", "rules.vat_check"), claim("vat", "rules.vat_check")),
        (claim("not-a-requirement", "rules.vat_check"),),
    ],
)
def test_ambiguous_or_foreign_claims_are_refused(declared: tuple[CapabilityClaim, ...]) -> None:
    with pytest.raises(ResolutionError):
        resolve(specification(), declared)


def test_a_reuse_claim_without_a_catalog_capability_is_invalid() -> None:
    with pytest.raises(ValueError, match="catalog capability"):
        CapabilityClaim(requirement_id="vat", resolution="REUSE_AS_IS")


def test_report_carries_the_tenant_of_the_specification() -> None:
    result = resolve(specification(tenant_id="tenant-other"))
    assert result.report.tenant_id == "tenant-other"
