# © Artur Czarnecki. All rights reserved.

"""Durable delegated invocation correlation (P2.1-S2C).

Maps canonical child ``ExecutionId`` to platform-issued
``DelegatedExecutionInvocationBinding`` without conflating provider-native
invocation identity with execution identity.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from intergrax.contracts.delegated_execution_invocation_binding import (
    DelegatedExecutionInvocationBinding,
)
from intergrax.contracts.execution_identity import ExecutionId, validate_execution_id

SCHEMA_DELEGATED_INVOCATION_CORRELATION_V1: Final = "delegated_invocation_correlation.v1"


class DelegatedInvocationCorrelationError(RuntimeError):
    """Base error for delegated invocation correlation persistence."""


DELEGATED_INVOCATION_CORRELATION_NOT_FOUND_MESSAGE: Final = "delegated invocation correlation was not found"
DELEGATED_INVOCATION_CORRELATION_INTEGRITY_FAILURE_MESSAGE: Final = (
    "delegated invocation correlation failed integrity validation"
)
DELEGATED_INVOCATION_CORRELATION_PERSISTENCE_UNAVAILABLE_MESSAGE: Final = (
    "delegated invocation correlation storage is unavailable"
)


class DelegatedInvocationCorrelationNotFoundError(DelegatedInvocationCorrelationError):
    """Raised when no durable correlation exists for the requested execution."""


class DelegatedInvocationCorrelationConflictError(DelegatedInvocationCorrelationError):
    """Raised when a different provider invocation is bound to the same execution."""


class DelegatedInvocationCorrelationIntegrityError(DelegatedInvocationCorrelationError):
    """Raised when stored correlation evidence fails validation."""


class DelegatedInvocationCorrelationPersistenceError(DelegatedInvocationCorrelationError):
    """Raised when durable correlation storage is unavailable or fails."""


class DelegatedInvocationCorrelationCompositionError(DelegatedInvocationCorrelationError):
    """Raised when correlation durability policy and store wiring are inconsistent."""


class DelegatedInvocationCorrelationDurabilityMode(StrEnum):
    """Explicit delegated invocation correlation durability posture at composition."""

    DISABLED = "disabled"
    REQUIRED = "required"
    NON_DURABLE_TEST = "non_durable_test"


class DelegatedInvocationCorrelationDurabilityPolicy(BaseModel):
    """Typed composition policy — no implicit constructor-arg durability."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: DelegatedInvocationCorrelationDurabilityMode = DelegatedInvocationCorrelationDurabilityMode.DISABLED


class DelegatedInvocationCorrelationRecord(BaseModel):
    """Immutable durable evidence: child execution ↔ platform-issued binding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["delegated_invocation_correlation.v1"] = SCHEMA_DELEGATED_INVOCATION_CORRELATION_V1
    binding: DelegatedExecutionInvocationBinding
    persisted_at: datetime

    @field_validator("persisted_at")
    @classmethod
    def _require_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("persisted_at must be timezone-aware")
        return value


def require_correlation_tenant_id(tenant_id: str | None) -> str:
    """Normalize the tenant of a scoped correlation read; blank or non-string fails closed (FRZ-TEN-10)."""
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id is required for delegated invocation correlation reads")
    return tenant_id.strip()


def correlation_record_tenant_id(record: DelegatedInvocationCorrelationRecord) -> str:
    return record.binding.provider_invocation.tenant_id


def correlation_record_in_tenant(
    record: DelegatedInvocationCorrelationRecord | None,
    tenant_id: str,
) -> DelegatedInvocationCorrelationRecord | None:
    """Return ``record`` only when it belongs to ``tenant_id``."""
    if record is None or correlation_record_tenant_id(record) != tenant_id:
        return None
    return record


def correlation_records_equivalent(
    left: DelegatedInvocationCorrelationRecord,
    right: DelegatedInvocationCorrelationRecord,
) -> bool:
    """Idempotency: same execution, binding, and digest proof."""
    return left.binding == right.binding


class DelegatedInvocationCorrelationStore(ABC):
    """Platform-owned, provider-neutral durable correlation port."""

    @property
    @abstractmethod
    def is_durable(self) -> bool:
        """Whether correlation survives process restart."""

    @abstractmethod
    def persist(self, record: DelegatedInvocationCorrelationRecord) -> None:
        """
        Append-once correlation for ``record.binding.execution_id``.

        Repeated persist of an equivalent record is a no-op. A different binding
        for the same execution_id fails closed.
        """

    @abstractmethod
    def get_by_execution_id(
        self,
        execution_id: ExecutionId,
        *,
        tenant_id: str,
    ) -> DelegatedInvocationCorrelationRecord | None:
        """
        Load correlation for a canonical child execution within ``tenant_id`` or ``None``.

        A record that belongs to another tenant is reported exactly like a missing one.
        """

    def _require_tenant_id(self, tenant_id: str) -> str:
        return require_correlation_tenant_id(tenant_id)

    def _validate_execution_id(self, execution_id: ExecutionId) -> ExecutionId:
        return validate_execution_id(execution_id)


__all__ = [
    "correlation_record_in_tenant",
    "correlation_record_tenant_id",
    "require_correlation_tenant_id",
    "DELEGATED_INVOCATION_CORRELATION_INTEGRITY_FAILURE_MESSAGE",
    "DELEGATED_INVOCATION_CORRELATION_NOT_FOUND_MESSAGE",
    "DELEGATED_INVOCATION_CORRELATION_PERSISTENCE_UNAVAILABLE_MESSAGE",
    "DelegatedInvocationCorrelationCompositionError",
    "DelegatedInvocationCorrelationConflictError",
    "DelegatedInvocationCorrelationNotFoundError",
    "DelegatedInvocationCorrelationDurabilityMode",
    "DelegatedInvocationCorrelationDurabilityPolicy",
    "DelegatedInvocationCorrelationError",
    "DelegatedInvocationCorrelationIntegrityError",
    "DelegatedInvocationCorrelationPersistenceError",
    "DelegatedInvocationCorrelationRecord",
    "DelegatedInvocationCorrelationStore",
    "SCHEMA_DELEGATED_INVOCATION_CORRELATION_V1",
    "correlation_records_equivalent",
]
