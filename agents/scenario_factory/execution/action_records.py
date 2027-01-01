# © Artur Czarnecki. All rights reserved.

"""CON-P-11 ``ActionProposal`` and what is recorded about it (SFP-S9-05).

A proposal states one write completely: target, parameters, dry-run result and compensation.
It holds a connection reference, never a credential.
"""

from __future__ import annotations

import json
import re
from typing import Annotated, ClassVar, Literal, Self

from intergrax.contracts.validation import compute_sha256_content_digest
from pydantic import model_validator

from ..contracts import (
    DecisionProposalLocator,
    Digest,
    HumanApprover,
    Identifier,
    SfxArtifactRecord,
    SfxRecord,
    Timestamp,
    WorkArtifactVersionLocator,
)
from ..contracts.base import ArrayOf, ArtifactVersionRef, SfxContractModel, bounded, matching, sorted_set

#: A pointer to a secret or connection the owner manages outside the factory.
ConnectionRef = Annotated[str, matching(r"^(secret|connection)://[A-Za-z0-9._/-]+$"), bounded(256)]
ActionStatus = Literal[
    "APPLIED",
    "ALREADY_APPLIED",
    "NOT_APPLIED",
    "SILENT_LOSS",
    "UNKNOWN",
    "COMPENSATED",
    "ALREADY_COMPENSATED",
]
_CREDENTIAL_NAME = re.compile(r"pass(word|wd|phrase)|secret|token|api_?key|credential|private_?key", re.IGNORECASE)


class ActionParameter(SfxContractModel):
    name: Identifier
    value: Annotated[str, bounded(2000)] | int | bool

    @model_validator(mode="after")
    def _no_credential(self) -> Self:
        if _CREDENTIAL_NAME.search(self.name):
            raise ValueError(f"parameter {self.name!r} looks like a credential; pass a connection reference instead")
        return self


class CompensationPlan(SfxContractModel):
    """How the write is taken back; approved together with the write."""

    operation_id: Identifier
    parameters: Annotated[ArrayOf[ActionParameter], sorted_set("name")]


def action_idempotency_key(
    *,
    tenant_id: str,
    scenario_id: str,
    system_id: str,
    operation_id: str,
    resource: str,
    parameters: tuple[ActionParameter, ...],
    request_ref: str,
) -> str:
    """One business request gives one key, whoever proposes it and however often."""
    body = [
        tenant_id,
        scenario_id,
        system_id,
        operation_id,
        resource,
        [[item.name, item.value] for item in sorted(parameters, key=lambda item: item.name)],
        request_ref,
    ]
    return compute_sha256_content_digest(json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode())


class ActionProposal(SfxArtifactRecord):
    """CON-P-11. One proposed write to a customer system, with its dry run."""

    SCHEMA_ID: ClassVar[str] = "sfx.action_proposal.v1"

    schema_version: Literal["sfx.action_proposal.v1"]
    inventory_ref: ArtifactVersionRef
    system_id: Identifier
    operation_id: Identifier
    connection_ref: ConnectionRef
    resource: Identifier
    parameters: Annotated[ArrayOf[ActionParameter], sorted_set("name")]
    request_ref: Identifier
    idempotency_key: Digest
    before_digest: Digest
    planned_changes: ArrayOf[Annotated[str, bounded(1000)]]
    compensation: CompensationPlan

    @model_validator(mode="after")
    def _key_is_derived(self) -> Self:
        expected = action_idempotency_key(
            tenant_id=self.tenant_id,
            scenario_id=self.scenario_id,
            system_id=self.system_id,
            operation_id=self.operation_id,
            resource=self.resource,
            parameters=self.parameters,
            request_ref=self.request_ref,
        )
        if self.idempotency_key != expected:
            raise ValueError("idempotency_key does not belong to this write")
        return self


class ActionApprovalRef(SfxRecord):
    """A person's approval of exactly one proposal digest, backed by a decision binding."""

    SCHEMA_ID: ClassVar[str] = "sfx.action_approval_ref.v1"

    schema_version: Literal["sfx.action_approval_ref.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    work_item_id: Identifier
    binding_id: Identifier
    approval_kind: Literal["ACTION_APPROVAL"]
    work_artifact_version_ref: WorkArtifactVersionLocator
    approved_artifact_digest: Digest
    decision_proposal_ref: DecisionProposalLocator
    approver: HumanApprover
    created_at: Timestamp


class ActionOutcome(SfxArtifactRecord):
    """What one execution or compensation of a proposal is known to have done."""

    SCHEMA_ID: ClassVar[str] = "sfx.action_outcome.v1"

    schema_version: Literal["sfx.action_outcome.v1"]
    proposal_ref: ArtifactVersionRef
    approval_binding_id: Identifier
    idempotency_key: Digest
    status: ActionStatus
    connector_error: Identifier | None = None
