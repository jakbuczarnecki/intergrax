# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Durable redrive effect identity bound to external operations (G-A02 / EXT-L4)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from intergrax.contracts.enterprise_reliability.effect_contract import (
    ExternalEffectContract,
    validate_external_effect_contract,
)
from intergrax.contracts.external_operation_redrive_authority import (
    ExternalOperationRedriveAuthorityError,
)


class ExternalOperationRedriveEffectBindingError(ExternalOperationRedriveAuthorityError):
    """Durable effect binding is missing or inconsistent."""


class ExternalOperationRedriveEffectBindingMismatchError(
    ExternalOperationRedriveEffectBindingError,
):
    """Supplied contract does not match the operation's durable authoritative binding."""


class ExternalOperationRedriveEffectBindingImmutableError(
    ExternalOperationRedriveEffectBindingError,
):
    """Effect binding cannot be changed after it is recorded."""


@dataclass(frozen=True, slots=True)
class BoundExternalOperationRedriveEffectIdentity:
    contract_id: str
    operation_key: str
    contract_digest: str
    provider_id: str | None = None
    tool_id: str | None = None
    physical_idempotency_key: str | None = None
    physical_effect_fingerprint: str | None = None
    binding_revision: int = 1


def compute_trusted_effect_contract_binding_digest(
    contract: ExternalEffectContract,
) -> str:
    validate_external_effect_contract(contract)
    payload = contract.model_dump(mode="json")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def bound_identity_from_trusted_contract(
    contract: ExternalEffectContract,
    *,
    provider_id: str | None = None,
    tool_id: str | None = None,
    physical_idempotency_key: str | None = None,
    physical_effect_fingerprint: str | None = None,
) -> BoundExternalOperationRedriveEffectIdentity:
    digest = compute_trusted_effect_contract_binding_digest(contract)
    return BoundExternalOperationRedriveEffectIdentity(
        contract_id=contract.contract_id,
        operation_key=contract.operation_key,
        contract_digest=digest,
        provider_id=provider_id,
        tool_id=tool_id,
        physical_idempotency_key=physical_idempotency_key,
        physical_effect_fingerprint=physical_effect_fingerprint,
    )


__all__ = [
    "BoundExternalOperationRedriveEffectIdentity",
    "ExternalOperationRedriveEffectBindingError",
    "ExternalOperationRedriveEffectBindingImmutableError",
    "ExternalOperationRedriveEffectBindingMismatchError",
    "bound_identity_from_trusted_contract",
    "compute_trusted_effect_contract_binding_digest",
]
