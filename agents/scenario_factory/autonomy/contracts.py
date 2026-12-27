# © Artur Czarnecki. All rights reserved.

"""CON-R2-02 ``AutonomyEnvelope`` (design: schemas/proposed) and the records of one grant.

The envelope is the human grant as data. It carries no executive authority field: nothing
here submits, approves or signs. ``SfxGrantRecord`` is the SFX view of a recorded grant and
of what was consumed under it; its revisions are immutable artifact versions.
"""

from __future__ import annotations

from typing import Annotated, ClassVar, Literal, Self

from pydantic import model_validator

from ..contracts import (
    ArrayOf,
    CurrencyCode,
    Digest,
    Identifier,
    NonNegativeInt,
    PositiveInt,
    PrincipalRef,
    ScenarioApprovalRef,
    SfxContractModel,
    SfxRecord,
    Timestamp,
)
from ..contracts.base import ArtifactVersionRef, NonEmptyArrayOf, bounded, sorted_set
from ..persistence.contracts import R2Record

EffectClass = Literal["CW_WRITE", "SANDBOX_RUN", "SEF_JOB_SANDBOX"]
GrantState = Literal["ACTIVE", "REVOKED"]
UseState = Literal["OPEN", "SETTLED", "UNMEASURED"]


class CostBudget(SfxContractModel):
    """Money in minor units; 0 means no paid budget, never unlimited."""

    currency: CurrencyCode
    max_amount: NonNegativeInt


class AutonomyEnvelope(R2Record):
    """CON-R2-02. Immutable, sealed bounds of one human grant for one mission."""

    SCHEMA_ID: ClassVar[str] = "sfx.autonomy_envelope.v1"

    schema_version: Literal["sfx.autonomy_envelope.v1"]
    tenant_id: Identifier
    mission_id: Identifier
    goal_digest: Digest
    blueprint_digest_pin: Digest
    #: ``binding_id`` of the SFX-CON-13 approval record.
    approval_ref: Identifier
    delegation_grant_ref: Identifier | None = None
    max_iterations: PositiveInt
    max_parallel_candidates: PositiveInt
    cost_budget: CostBudget
    mission_deadline: Timestamp
    allowed_asset_refs: Annotated[NonEmptyArrayOf[Identifier], sorted_set()]
    allowed_effect_classes: Annotated[NonEmptyArrayOf[EffectClass], sorted_set()]
    deny_egress: Literal[True]
    stop_on_stagnation_rounds: PositiveInt


class GrantUse(SfxContractModel):
    """One admitted submit or run, with what it reserved and what it was measured to cost."""

    use_id: Identifier
    iteration_id: Identifier
    candidate_id: Identifier
    effect_class: EffectClass
    reserved_cost: NonNegativeInt
    #: Measured cost; ``None`` while open or when the consumption is unmeasured.
    measured_cost: NonNegativeInt | None
    state: UseState

    @model_validator(mode="after")
    def _measured(self) -> Self:
        if (self.state == "SETTLED") != (self.measured_cost is not None):
            raise ValueError("a measured cost belongs to a settled use and only to it")
        return self

    @property
    def charged(self) -> int:
        """Cost counted against the budget: measured when known, else the reservation."""
        return self.reserved_cost if self.measured_cost is None else self.measured_cost


class SfxGrantRecord(SfxRecord):
    """One revision of a recorded grant. Everything but state and uses never changes."""

    SCHEMA_ID: ClassVar[str] = "sfx.autonomy_grant_record.v1"

    schema_version: Literal["sfx.autonomy_grant_record.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    envelope: AutonomyEnvelope
    approval_digest: Digest
    proposed_by: PrincipalRef
    recorded_by: PrincipalRef
    recorded_at: Timestamp
    expires_at: Timestamp
    changed_at: Timestamp
    state: GrantState
    revoked_by: PrincipalRef | None
    revoked_at: Timestamp | None
    revocation_reason: Annotated[str, bounded(500)] | None
    uses: ArrayOf[GrantUse]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.envelope.tenant_id, self.envelope.mission_id) != (self.tenant_id, self.mission_id):
            raise ValueError("the envelope belongs to another tenant or mission")
        if self.recorded_by.actor_kind != "HUMAN":
            raise ValueError("only a human records a grant")
        revoked = self.state == "REVOKED"
        if revoked != (self.revoked_by is not None) or revoked != (self.revoked_at is not None):
            raise ValueError("revocation fields belong to a revoked grant and only to it")
        return self


class GrantRequest(SfxRecord):
    """Payload of the record operation. It carries no identity of the person recording."""

    SCHEMA_ID: ClassVar[str] = "sfx.autonomy_grant_request.v1"

    schema_version: Literal["sfx.autonomy_grant_request.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    envelope: AutonomyEnvelope
    approval: ScenarioApprovalRef
    blueprint_ref: ArtifactVersionRef
    proposed_by: PrincipalRef
    expires_at: Timestamp


class GrantQuery(SfxRecord):
    """Payload of the read and status operations."""

    SCHEMA_ID: ClassVar[str] = "sfx.autonomy_grant_query.v1"

    schema_version: Literal["sfx.autonomy_grant_query.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier


class GrantRevocation(SfxRecord):
    """Payload of the revoke operation."""

    SCHEMA_ID: ClassVar[str] = "sfx.autonomy_grant_revocation.v1"

    schema_version: Literal["sfx.autonomy_grant_revocation.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    reason: Annotated[str, bounded(500)]


class GrantStatus(SfxRecord):
    """Derived view of a grant at one instant; not an authority and never persisted."""

    SCHEMA_ID: ClassVar[str] = "sfx.autonomy_grant_status.v1"

    schema_version: Literal["sfx.autonomy_grant_status.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    envelope_digest: Digest
    at: Timestamp
    state: Literal["ACTIVE", "REVOKED", "EXPIRED", "DEADLINE_PASSED"]
    #: False until the configuration turns bounded autonomy on.
    activated: bool
    consumption_known: bool
    iterations_used: NonNegativeInt
    cost_charged: NonNegativeInt
    open_candidates: NonNegativeInt


class UseRequest(SfxContractModel):
    """What a submit or run asks for, before it happens."""

    scenario_id: Identifier
    mission_id: Identifier
    use_id: Identifier
    iteration_id: Identifier
    candidate_id: Identifier
    effect_class: EffectClass
    asset_refs: Annotated[ArrayOf[Identifier], sorted_set()]
    goal_digest: Digest
    blueprint_digest: Digest
    currency: CurrencyCode
    #: Upper bound of the cost; ``None`` is an unknown cost and is refused.
    estimated_cost: NonNegativeInt | None
    needs_egress: bool = False


class GrantPermit(SfxContractModel):
    """Evidence that one use was admitted and reserved. It is not an authority to submit."""

    tenant_id: Identifier
    mission_id: Identifier
    use_id: Identifier
    envelope_digest: Digest
    grant_revision: PositiveInt
