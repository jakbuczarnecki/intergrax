# © Artur Czarnecki. All rights reserved.

"""SFP-S9-01: system inventory and capability match over synthetic systems."""

from __future__ import annotations

from typing import Any

import pytest
from intergrax.contracts.capability_catalog import CapabilityKind
from pydantic import ValidationError

from agents.scenario_factory.resolution import ResolutionError
from agents.scenario_factory.resolution.inventory import DataSet, SystemInventory, SystemOperation
from agents.scenario_factory.resolution.system_match import (
    CustomerSystem,
    ProviderClaim,
    build_system_inventory,
)
from agents.scenario_factory.tests.resolution.support import AUTHOR, NOW, catalog, specification

pytestmark = pytest.mark.unit


def _spec(*integration_ids: str) -> Any:
    return specification(
        integrations_required=[
            {"integration_id": i, "purpose": "synthetic", "direction": "BIDIRECTIONAL"} for i in integration_ids
        ]
    )


def _system(system_id: str = "erp", name: str = "Acme ERP", integrations: tuple[str, ...] = ("erp",)) -> CustomerSystem:
    return CustomerSystem(
        system_id=system_id,
        name=name,
        product="synthetic-erp",
        integration_ids=integrations,
        data=(DataSet(data_id="orders", description="orders", classification="CONFIDENTIAL"),),
        operations=(
            SystemOperation(operation_id="read_orders", access="READ", data_id="orders"),
            SystemOperation(operation_id="update_order", access="WRITE", data_id="orders"),
        ),
    )


def _claim(logical_id: str = "erp.read_orders", operations: tuple[str, ...] = ("read_orders",)) -> ProviderClaim:
    return ProviderClaim(
        system_id="erp",
        operation_ids=operations,
        kind=CapabilityKind.TOOL,
        logical_id=logical_id,
        evidence_ref="evidence:provider-docs",
    )


def _build(systems: tuple[CustomerSystem, ...], claims: tuple[ProviderClaim, ...], **kwargs: Any) -> SystemInventory:
    spec = kwargs.pop("spec", None) or _spec("erp")
    return build_system_inventory(
        spec,
        systems,
        claims,
        kwargs.pop("source", catalog()),
        artifact_id="sfx:ref1:inventory",
        version=1,
        created_at=NOW,
        created_by=AUTHOR,
    )


def test_matched_operations_have_a_provider_and_the_rest_a_gap_with_a_closing_route() -> None:
    spec = _spec("erp")
    inventory = _build((_system(),), (_claim(),), spec=spec)
    system = inventory.systems[0]
    assert system.providers[0].capability_id == "tool:tools.ref1:erp.read_orders"
    assert system.providers[0].operation_ids == ("read_orders",)
    (gap,) = system.gaps
    assert (gap.operation_ids, gap.gap_class, gap.closing_route) == (
        ("update_order",),
        "incomplete",
        "EXTEND_PROVIDER",
    )
    assert inventory.gap_count == 1
    assert inventory.specification_ref == spec.artifact_ref()
    assert inventory.scenario_id == spec.scenario_id
    inventory.verify_digest()


def test_a_system_named_like_a_catalog_entry_is_not_matched_by_name() -> None:
    inventory = _build((_system(name="erp.read_orders"),), ())
    (gap,) = inventory.systems[0].gaps
    assert inventory.systems[0].providers == ()
    assert gap.closing_route == "DECLARE_PROVIDER_CLAIM"
    assert set(gap.operation_ids) == {"read_orders", "update_order"}


@pytest.mark.parametrize(
    ("logical_id", "source", "gap_class", "route"),
    [
        ("erp.nothing", None, "missing_capability", "ACQUIRE_CAPABILITY"),
        ("erp.read_orders", "two", "conflict", "SELECT_SOURCE"),
    ],
)
def test_each_gap_states_its_class_and_how_to_close_it(
    logical_id: str, source: str | None, gap_class: str, route: str
) -> None:
    from intergrax.capability_catalog.federation import FederatedCapabilityCatalog

    from agents.scenario_factory.tests.resolution.support import StaticSource

    extra = {}
    if source:
        extra["source"] = FederatedCapabilityCatalog(
            (StaticSource("a", ("erp.read_orders",)), StaticSource("b", ("erp.read_orders",)))
        )
    inventory = _build((_system(),), (_claim(logical_id, ("read_orders", "update_order")),), **extra)
    (gap,) = inventory.systems[0].gaps
    assert (gap.gap_class, gap.closing_route) == (gap_class, route)


@pytest.mark.parametrize(
    ("claims", "systems", "spec_ids", "code"),
    [
        ((), (), ("erp",), "no_systems"),
        ((), (_system(),), ("erp", "crm"), "unmapped_integration"),
        ((), (_system(integrations=("erp", "crm")),), ("erp",), "unknown_integration"),
        ((_claim(), _claim()), (_system(),), ("erp",), "duplicate_claim"),
        ((_claim(operations=("nope",)),), (_system(),), ("erp",), "unknown_operation"),
        ((_claim(),), (_system("crm"),), ("erp",), "unknown_system"),
        ((), (_system(), _system()), ("erp",), "duplicate_system"),
    ],
)
def test_unusable_input_is_refused(
    claims: tuple[ProviderClaim, ...],
    systems: tuple[CustomerSystem, ...],
    spec_ids: tuple[str, ...],
    code: str,
) -> None:
    with pytest.raises(ResolutionError) as error:
        _build(systems, claims, spec=_spec(*spec_ids))
    assert error.value.code == f"sfx.resolution.{code}"


def test_a_claim_without_evidence_and_an_uncovered_operation_are_invalid() -> None:
    with pytest.raises(ValidationError):
        ProviderClaim(system_id="erp", operation_ids=("a",), kind=CapabilityKind.TOOL, logical_id="x")  # type: ignore[call-arg]
    inventory = _build((_system(),), ())
    fields = inventory.model_dump(mode="json")
    fields["systems"][0]["gaps"] = []
    fields["gap_count"] = 0
    with pytest.raises(ValidationError, match="exactly one"):
        SystemInventory.model_validate(fields)
