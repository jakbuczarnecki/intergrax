# © Artur Czarnecki. All rights reserved.

"""What a delegated submit asks of other owners: the grant (SFS-W3-02) and SEF-X.

``DelegationGrants`` is satisfied by ``autonomy.AutonomyGrantService``, which is off unless its
``AutonomyActivation`` says otherwise. SEF-X publishes no grant validation (OD-SEF-R2 and
OD-SFX-R2-01 are unsigned), so the capability has no product implementation and a delegated
submit fails closed. Its field names stay provisional until the SEF owner publishes them.
"""

from __future__ import annotations

from typing import Protocol

from agents.scenario_factory.autonomy import GrantPermit, SfxGrantRecord, UseRequest
from agents.scenario_factory.contracts import PrincipalRef, SefIntentDraft
from agents.scenario_factory.contracts.base import Digest, Identifier, SfxContractModel
from agents.scenario_factory.persistence import SfxScope


class DelegationGrants(Protocol):
    """The grant of a mission; a mission has at most one."""

    def read(self, scope: SfxScope, scenario_id: str, mission_id: str) -> SfxGrantRecord: ...

    def authorize(self, scope: SfxScope, request: UseRequest, *, actor: PrincipalRef) -> GrantPermit:
        """Check and reserve in one atomic write; a ``use_id`` is admitted once."""
        ...

    def settle(
        self,
        scope: SfxScope,
        scenario_id: str,
        mission_id: str,
        use_id: str,
        *,
        measured_cost: int | None,
        actor: PrincipalRef,
    ) -> SfxGrantRecord:
        """Close an admitted use with its metered cost; ``None`` blocks every further use."""
        ...


class SefGrantAcceptance(SfxContractModel):
    """SEF-X states that it validates this grant for this intent (PENDING: not published)."""

    tenant_id: Identifier
    mission_id: Identifier
    grant_ref: Identifier
    envelope_digest: Digest
    intent_id: Identifier
    owner_record_ref: Identifier


class SefGrantValidationCapability(Protocol):
    """The SEF-X owner capability (PENDING CON-N-01 extension for delegated submit)."""

    def accept_delegated(
        self, *, tenant_id: str, mission_id: str, grant_ref: str, envelope_digest: str, intent: SefIntentDraft
    ) -> SefGrantAcceptance | None:
        """``None`` when SEF-X does not accept a delegated submit of this intent."""
        ...
