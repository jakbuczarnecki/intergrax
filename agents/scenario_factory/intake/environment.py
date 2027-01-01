# © Artur Czarnecki. All rights reserved.

"""Environment classes of the customer data plane (SFP-S7-01) and the decisions that switch them on.

``LAB`` holds synthetic data only. ``CUSTOMER_SANDBOX`` processes a copy under a processing record and
``SHADOW`` reads live data; neither has an effect outside. Both stay switched off for real customer data
until the signed references of the open decisions are handed in; nothing here invents or verifies one.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from agents.scenario_factory.contracts import Identifier, SfxContractModel

EnvironmentClass = Literal["LAB", "CUSTOMER_SANDBOX", "SHADOW"]
CustomerEnvironmentClass = Literal["CUSTOMER_SANDBOX", "SHADOW"]
DataOrigin = Literal["SYNTHETIC", "CUSTOMER"]
DecisionId = Literal["OD-P-01", "OD-P-02", "OD-P-03"]


class DecisionReference(SfxContractModel):
    """A signed decision as the caller hands it in: which one, where it is and who signed it."""

    decision_id: DecisionId
    reference: Identifier
    signed_by: Identifier


def missing_decisions(decisions: Iterable[DecisionReference], required: Iterable[DecisionId]) -> tuple[str, ...]:
    """The required decisions that no reference was handed in for."""
    given = {item.decision_id for item in decisions}
    return tuple(sorted(set(required) - given))
