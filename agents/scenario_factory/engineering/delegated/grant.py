# © Artur Czarnecki. All rights reserved.

"""What a delegated submit asks of other owners: the grant (SFS-W3-02) and SEF-X.

Neither Protocol has a product implementation here. No grant owner is wired yet, and SEF-X
publishes no grant validation (OD-SEF-R2 and OD-SFX-R2-01 are unsigned), so a delegated
submit fails closed. The field names follow the proposed grant payload of the SFX R2 to
SEF-X amendment and stay provisional until the owners publish their contracts.
"""

from __future__ import annotations

from typing import Annotated, Literal, Protocol

from agents.scenario_factory.contracts import SefIntentDraft
from agents.scenario_factory.contracts.base import (
    ArrayOf,
    Digest,
    Identifier,
    SfxContractModel,
    Timestamp,
    bounded,
    sorted_set,
)

RootPath = Annotated[str, bounded(1000)]

GrantOutcome = Literal["GRANTED", "MISSING", "EXPIRED", "REVOKED", "EXHAUSTED", "FOREIGN", "UNVERIFIABLE"]


class DelegationGrantView(SfxContractModel):
    """The scope of one verified grant; a view, not the authority."""

    grant_ref: Identifier
    grant_digest: Digest
    tenant_id: Identifier
    issuer_operator_id: Identifier
    mission_id: Identifier
    goal_digest: Digest
    blueprint_digest: Digest
    allowed_workspace_roots: Annotated[ArrayOf[RootPath], sorted_set()]
    allowed_modes: Annotated[ArrayOf[Literal["AGENTIC_ENGINEERING"]], sorted_set()]
    deny_egress: bool
    expires_at: Timestamp


class GrantConsumption(SfxContractModel):
    """The owner's answer to one consumption, bound to exactly what was asked."""

    outcome: GrantOutcome
    tenant_id: Identifier
    grant_ref: Identifier
    intent_id: Identifier
    draft_digest: Digest


class DelegationGrantAuthority(Protocol):
    def read_grant(self, *, tenant_id: str, grant_ref: str) -> DelegationGrantView | None:
        """The verified grant of this tenant, else ``None``."""
        ...

    def consume(
        self, *, tenant_id: str, grant_ref: str, grant_digest: str, intent_id: str, draft_digest: str
    ) -> GrantConsumption:
        """Atomically check the grant now and count this submission against its budget.

        One ``intent_id`` counts once, but every call checks expiry and revocation again, so a
        retry of an unknown send outcome neither spends twice nor survives a revocation.
        """
        ...


class SefGrantAcceptance(SfxContractModel):
    """SEF-X states that it validates this grant for this intent (PENDING: not published)."""

    tenant_id: Identifier
    grant_ref: Identifier
    grant_digest: Digest
    intent_id: Identifier
    owner_record_ref: Identifier


class SefGrantValidationCapability(Protocol):
    """The SEF-X owner capability (PENDING CON-N-01 extension for delegated submit)."""

    def accept_delegated(
        self, *, tenant_id: str, grant_ref: str, grant_digest: str, intent: SefIntentDraft
    ) -> SefGrantAcceptance | None:
        """``None`` when SEF-X does not accept a delegated submit of this intent."""
        ...
