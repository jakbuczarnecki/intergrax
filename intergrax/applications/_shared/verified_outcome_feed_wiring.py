# © Artur Czarnecki. All rights reserved.

"""Compose the verified outcome feed (IIS-W7-01) for a host with adaptation enabled."""

from __future__ import annotations

from intergrax.applications._shared.adaptive_wiring import ApplicationAdaptiveWiring
from intergrax.runtime.execution.verified_outcome_feed import VerifiedOutcomeFeed, VerifiedOutcomeFeedResult

__all__ = ["VerifiedOutcomeFeedResult", "wire_verified_outcome_feed"]


def wire_verified_outcome_feed(wiring: ApplicationAdaptiveWiring, *, tenant_id: str) -> VerifiedOutcomeFeed | None:
    """The feed of a host with adaptation enabled for ``tenant_id``; ``None`` otherwise."""
    if wiring.signal_collector is None:
        return None
    return VerifiedOutcomeFeed(wiring.signal_collector, tenant_id=tenant_id)
