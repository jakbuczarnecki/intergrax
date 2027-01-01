# © Artur Czarnecki. All rights reserved.

"""Customer systems reachable only as an MCP server or an automation platform (SFP-S9-04).

The factory builds no client of its own (specification 1.8). Such a system is an unsupported gap
until the composition names a platform client for its channel; none exists in the platform today.
A named client is only an admission to matching: its claim then passes the same catalog match as
any provider, and what is matched is used under the same policy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from intergrax.contracts.capability_catalog.kind import CapabilityKind

from ..contracts import SfxContractModel
from ..contracts.base import bounded
from .inventory import AccessChannel, SystemGap

if TYPE_CHECKING:
    from .system_match import ProviderClaim

UnsupportedChannel = Literal["MCP_SERVER_ONLY", "AUTOMATION_PLATFORM_ONLY"]

_DETAIL_LIMIT = 1000
_MISSING: dict[AccessChannel, str] = {
    "MCP_SERVER_ONLY": (
        "reachable only as an MCP server; missing: an MCP client as a governed platform provider; owner: platform owner"
    ),
    "AUTOMATION_PLATFORM_ONLY": (
        "reachable only through an automation platform; missing: a platform provider that consumes the "
        "customer's automation; owner: platform owner. If the automation platform has an HTTP API with an "
        "ordinary connector, declare it as its own DIRECT system"
    ),
}


class PlatformChannelClient(SfxContractModel):
    """One catalog capability that the platform delivers as the client of a channel."""

    channel: UnsupportedChannel
    kind: CapabilityKind
    logical_id: Annotated[str, bounded(256)]
    source_id: Annotated[str, bounded(256)]


def split_by_support(
    channel: AccessChannel,
    claims: tuple[ProviderClaim, ...],
    clients: tuple[PlatformChannelClient, ...],
) -> tuple[tuple[ProviderClaim, ...], tuple[ProviderClaim, ...]]:
    """Claims that may be matched, and claims that name no platform client of the channel."""
    if channel == "DIRECT":
        return claims, ()
    served = {(item.kind, item.logical_id, item.source_id) for item in clients if item.channel == channel}
    usable = tuple(claim for claim in claims if (claim.kind, claim.logical_id, claim.source_id) in served)
    return usable, tuple(claim for claim in claims if claim not in usable)


def unsupported_gap(
    system_id: str,
    channel: AccessChannel,
    unclaimed_ids: tuple[str, ...],
    refused: tuple[ProviderClaim, ...],
    clients: tuple[PlatformChannelClient, ...],
) -> SystemGap | None:
    """The gap of the operations the platform cannot reach; without any client that is all of them."""
    if channel == "DIRECT":
        return None
    operations = {operation_id for claim in refused for operation_id in claim.operation_ids}
    if all(item.channel != channel for item in clients):
        operations |= set(unclaimed_ids)
    if not operations:
        return None
    detail = f"unsupported: {system_id} is {_MISSING[channel]}"
    if refused:
        names = ", ".join(f"{claim.kind.value}:{claim.logical_id}" for claim in refused)
        detail = f"{detail}. {len(refused)} claim(s) name no platform client and are not used: {names}"
    return SystemGap(
        operation_ids=tuple(sorted(operations)),
        gap_class="missing_capability",
        closing_route="REQUEST_PLATFORM_SUPPORT",
        detail=detail[:_DETAIL_LIMIT],
    )
