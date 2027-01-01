# © Artur Czarnecki. All rights reserved.

"""SFP-S9-04: customer systems reachable only as an MCP server or an automation platform."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.capability_catalog.federation import FederatedCapabilityCatalog
from intergrax.contracts.capability_catalog import CapabilityKind
from intergrax.contracts.runtime_policy import PolicyAction
from pydantic import ValidationError

from agents.scenario_factory.execution.action_propose import require_writable
from agents.scenario_factory.execution.errors import ActionRefused
from agents.scenario_factory.resolution.channel_support import PlatformChannelClient, UnsupportedChannel
from agents.scenario_factory.resolution.inventory import (
    AccessChannel,
    DataSet,
    InventorySystem,
    SystemInventory,
    SystemOperation,
)
from agents.scenario_factory.resolution.system_match import CustomerSystem, ProviderClaim, build_system_inventory
from agents.scenario_factory.tests.execution.write_support import World
from agents.scenario_factory.tests.resolution.support import AUTHOR, NOW, StaticSource, catalog, specification

pytestmark = pytest.mark.unit

ONLY_CHANNELS: tuple[UnsupportedChannel, ...] = ("MCP_SERVER_ONLY", "AUTOMATION_PLATFORM_ONLY")
SOURCE = "tools.ref1"


def _system(system_id: str, channel: AccessChannel = "DIRECT") -> CustomerSystem:
    return CustomerSystem(
        system_id=system_id,
        name=system_id,
        product="synthetic",
        reached_through=channel,
        integration_ids=(system_id,),
        data=(DataSet(data_id="orders", description="orders", classification="CONFIDENTIAL"),),
        operations=(
            SystemOperation(operation_id="read_orders", access="READ", data_id="orders"),
            SystemOperation(operation_id="update_order", access="WRITE", data_id="orders"),
        ),
    )


def _claim(
    system_id: str,
    logical_id: str = "erp.read_orders",
    operations: tuple[str, ...] = ("read_orders", "update_order"),
    source_id: str | None = SOURCE,
) -> ProviderClaim:
    return ProviderClaim(
        system_id=system_id,
        operation_ids=operations,
        kind=CapabilityKind.TOOL,
        logical_id=logical_id,
        source_id=source_id,
        evidence_ref="evidence:double",
    )


def _client(
    channel: UnsupportedChannel = "MCP_SERVER_ONLY", logical_id: str = "erp.read_orders"
) -> PlatformChannelClient:
    return PlatformChannelClient(channel=channel, kind=CapabilityKind.TOOL, logical_id=logical_id, source_id=SOURCE)


def _build(
    systems: tuple[CustomerSystem, ...],
    claims: tuple[ProviderClaim, ...] = (),
    clients: tuple[PlatformChannelClient, ...] = (),
    source: FederatedCapabilityCatalog | None = None,
) -> SystemInventory:
    spec = specification(
        integrations_required=[
            {"integration_id": s.system_id, "purpose": "synthetic", "direction": "BIDIRECTIONAL"} for s in systems
        ]
    )
    return build_system_inventory(
        spec,
        systems,
        claims,
        source or catalog(),
        artifact_id="sfx:ref1:inventory",
        version=1,
        created_at=NOW,
        created_by=AUTHOR,
        platform_clients=clients,
    )


def _system_of(inventory: SystemInventory, system_id: str) -> InventorySystem:
    system = inventory.system(system_id)
    assert system is not None
    return system


@pytest.mark.parametrize(
    ("channel", "missing"),
    [("MCP_SERVER_ONLY", "MCP client"), ("AUTOMATION_PLATFORM_ONLY", "consumes the customer's automation")],
)
@pytest.mark.parametrize("claimed", [False, True])
def test_the_system_is_recorded_as_a_named_unsupported_gap(
    channel: UnsupportedChannel, missing: str, claimed: bool
) -> None:
    # A claim on an ordinary catalog tool, even a real one, never turns such a system into a match.
    claims = (_claim("crm"),) if claimed else ()
    inventory = _build((_system("crm", channel),), claims)
    system = _system_of(inventory, "crm")
    assert (system.reached_through, system.providers, inventory.gap_count) == (channel, (), 1)
    (gap,) = system.gaps
    assert gap.operation_ids == ("read_orders", "update_order")
    assert (gap.gap_class, gap.closing_route) == ("missing_capability", "REQUEST_PLATFORM_SUPPORT")
    assert gap.detail.startswith("unsupported: crm ")
    assert missing in gap.detail and "owner: platform owner" in gap.detail
    assert ("tool:erp.read_orders" in gap.detail) is claimed
    with pytest.raises(ActionRefused, match="close the gap"):
        require_writable(inventory, "crm", "update_order")
    inventory.verify_digest()


def test_an_unsupported_system_does_not_block_the_others() -> None:
    inventory = _build(
        (_system("erp"), _system("crm", "MCP_SERVER_ONLY"), _system("flows", "AUTOMATION_PLATFORM_ONLY")),
        (_claim("erp"),),
    )
    assert [s.system_id for s in inventory.systems] == ["crm", "erp", "flows"]
    assert _system_of(inventory, "erp").gaps == ()
    assert _system_of(inventory, "erp").providers[0].capability_id == f"tool:{SOURCE}:erp.read_orders"
    assert inventory.gap_count == 2


def test_an_automation_platform_with_an_ordinary_connector_is_an_ordinary_provider() -> None:
    inventory = _build((_system("n8n"),), (_claim("n8n"),))
    assert _system_of(inventory, "n8n").providers and inventory.gap_count == 0


@pytest.mark.parametrize("channel", ONLY_CHANNELS)
def test_a_later_platform_client_is_matched_like_any_provider(channel: UnsupportedChannel) -> None:
    inventory = _build((_system("crm", channel),), (_claim("crm"),), (_client(channel),))
    system = _system_of(inventory, "crm")
    assert system.gaps == ()
    assert system.providers[0].capability_id == f"tool:{SOURCE}:erp.read_orders"
    require_writable(inventory, "crm", "update_order")


@pytest.mark.parametrize(
    ("client", "claim"),
    [
        (_client("AUTOMATION_PLATFORM_ONLY"), _claim("crm")),
        (_client(), _claim("crm", source_id=None)),
        (_client(), _claim("crm", source_id="tools.other")),
        (_client(logical_id="erp.mcp"), _claim("crm")),
    ],
)
def test_only_a_claim_of_exactly_the_client_of_its_channel_is_used(
    client: PlatformChannelClient, claim: ProviderClaim
) -> None:
    system = _system_of(_build((_system("crm", "MCP_SERVER_ONLY"),), (claim,), (client,)), "crm")
    assert system.providers == ()
    assert {gap.closing_route for gap in system.gaps} == {"REQUEST_PLATFORM_SUPPORT"}


def test_a_client_passes_the_same_catalog_match_as_any_provider() -> None:
    systems = (_system("crm", "MCP_SERVER_ONLY"),)
    claims = (_claim("crm", "erp.mcp"),)
    absent = _build(systems, claims, (_client(logical_id="erp.mcp"),))
    (gap,) = _system_of(absent, "crm").gaps
    assert (gap.gap_class, gap.closing_route) == ("missing_capability", "ACQUIRE_CAPABILITY")
    listed = _build(
        systems,
        claims,
        (_client(logical_id="erp.mcp"),),
        FederatedCapabilityCatalog((StaticSource(SOURCE, ("erp.mcp",)),)),
    )
    assert _system_of(listed, "crm").providers


def test_a_supported_channel_reports_refused_and_unclaimed_operations_apart() -> None:
    claims = (_claim("crm", "erp.other", ("update_order",)),)
    system = _system_of(_build((_system("crm", "MCP_SERVER_ONLY"),), claims, (_client(),)), "crm")
    assert {(g.operation_ids, g.closing_route) for g in system.gaps} == {
        (("read_orders",), "DECLARE_PROVIDER_CLAIM"),
        (("update_order",), "REQUEST_PLATFORM_SUPPORT"),
    }


def test_many_long_claims_keep_the_gap_within_its_bound() -> None:
    system = _system("crm", "AUTOMATION_PLATFORM_ONLY")
    many = system.model_copy(
        update={
            "operations": tuple(
                SystemOperation(operation_id=f"op{i}", access="READ", data_id="orders") for i in range(9)
            )
        }
    )
    claims = tuple(_claim("crm", str(i) * 256, (f"op{i}",)) for i in range(9))
    (gap,) = _system_of(_build((many,), claims), "crm").gaps
    assert len(gap.detail) == 1000 and "owner: platform owner" in gap.detail


def test_an_unknown_channel_is_refused() -> None:
    with pytest.raises(ValidationError):
        CustomerSystem.model_validate(_system("crm").model_dump() | {"reached_through": "SCREEN_SCRAPING"})
    with pytest.raises(ValidationError):
        PlatformChannelClient.model_validate(_client().model_dump() | {"channel": "DIRECT"})


async def test_a_write_through_a_platform_client_passes_the_same_policy(tmp_path: Path) -> None:
    class McpWorld(World):
        def _inventory(self) -> SystemInventory:
            direct = super()._inventory()
            system = direct.systems[0]
            declared = CustomerSystem.model_validate(
                system.model_dump(exclude={"providers", "gaps", "reached_through"})
                | {"reached_through": "MCP_SERVER_ONLY"}
            )
            claim = _claim("erp", operations=("read_orders", "reopen_order", "update_order"))
            built = _build((declared,), (claim,), (_client(),))
            # The write path reads the type from the stored specification the inventory names.
            return SystemInventory.sealed(**{**dict(built), "specification_ref": self.specification.artifact_ref()})

    world = McpWorld(tmp_path)
    proposal = world.propose()
    approval = world.approve(proposal)
    world.authorization.action = PolicyAction.DENY
    with pytest.raises(ActionRefused, match="not_authorized"):
        await world.execute(proposal, approval)
    assert world.system.writes == 0
    with pytest.raises(ActionRefused, match="close the gap"):
        world.propose(operation_id="unmatched_write", request_ref="r2", name="p2")
