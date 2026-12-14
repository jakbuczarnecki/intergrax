# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Governance-owned promotion stage approval contracts (AHS-XP-07).

An approval reference is an opaque token issued by the Governance owner when a human approval is
recorded. The reference alone grants nothing: authority exists only when ``verify`` finds a stored,
unexpired, unrevoked record whose scope equals the requested scope exactly.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum
from typing import Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class StageApprovalStage(StrEnum):
    SHADOW = "shadow"
    CANARY = "canary"
    PRODUCTION = "production"


class StageApprovalRefusal(StrEnum):
    UNKNOWN_REFERENCE = "unknown_reference"
    SCOPE_MISMATCH = "scope_mismatch"
    EXPIRED = "expired"
    REVOKED = "revoked"


class StageApprovalError(ValueError):
    """Invalid approval input (for example self-approval or a non-positive timeout)."""


class StageApprovalRefusedError(StageApprovalError):
    """The reference does not authorize the requested scope. Always fail closed."""

    def __init__(self, reason: StageApprovalRefusal) -> None:
        self.reason = reason
        super().__init__(f"stage approval refused: {reason.value}")


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageApprovalScope(_Frozen):
    """Exact binding of one approval: tenant, workspace, artifact version and stage."""

    tenant_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    artifact_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    stage: StageApprovalStage


class StageApproval(_Frozen):
    """A stored human approval for exactly one scope."""

    scope: StageApprovalScope
    approver_id: str = Field(min_length=1)
    requested_by: str = Field(min_length=1)
    granted_at: AwareDatetime
    expires_at: AwareDatetime


class StageApprovalGrant(_Frozen):
    """Result of recording an approval: the opaque reference and the stored record."""

    reference: str = Field(min_length=1, repr=False)
    approval: StageApproval


class StageApprovalLookupPort(Protocol):
    """Read side consumed by promotion authorities (ADAS link: AHS-W6-01)."""

    def verify(
        self,
        reference: str,
        scope: StageApprovalScope,
        *,
        now: datetime | None = None,
    ) -> StageApproval:
        """Return the approval, or raise ``StageApprovalRefusedError``."""
        ...


class StageApprovalStorePort(StageApprovalLookupPort, Protocol):
    """Governance owner write side."""

    def grant(
        self,
        scope: StageApprovalScope,
        *,
        approver_id: str,
        requested_by: str,
        timeout: timedelta | None = None,
        now: datetime | None = None,
    ) -> StageApprovalGrant: ...

    def revoke(self, reference: str, scope: StageApprovalScope) -> None: ...
