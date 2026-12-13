# © Artur Czarnecki. All rights reserved.

"""A non-ASCII authorization MAC is the existing rejection, not an unhandled TypeError."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from intergrax.contracts.certified_owner_loss_evidence import CertifiedOwnerLossReason
from intergrax.contracts.worker_execution_ownership_revocation import (
    WorkerExecutionOwnershipRevocationAuthorizationV1,
)
from intergrax.runtime.external_operations.worker_execution_ownership_revocation_trust import (
    WorkerExecutionOwnershipRevocationAuthorizationRejectedError,
    WorkerExecutionOwnershipRevocationTrustMaterial,
    compute_worker_execution_ownership_revocation_authorization_mac,
    verify_worker_execution_ownership_revocation_authorization_mac,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_TRUST = WorkerExecutionOwnershipRevocationTrustMaterial(mac_key=b"k" * 32)


def _authorization(mac: str) -> WorkerExecutionOwnershipRevocationAuthorizationV1:
    now = datetime.now(UTC)
    return WorkerExecutionOwnershipRevocationAuthorizationV1(
        authorization_id="auth-1",
        supervision_authority_id="authority",
        tenant_id="t-1",
        operation_id="op-1",
        worker_instance_id="w-1",
        ownership_epoch=1,
        bound_store_revision=1,
        loss_reason=CertifiedOwnerLossReason.WORKER_LOST,
        authorized_at=now,
        valid_until=now + timedelta(minutes=5),
        authorization_digest="digest",
        authorization_mac=mac,
    )


def test_valid_mac_verifies() -> None:
    mac = compute_worker_execution_ownership_revocation_authorization_mac(_authorization("pending"), trust=_TRUST)
    verify_worker_execution_ownership_revocation_authorization_mac(_authorization(mac), trust=_TRUST)


@pytest.mark.parametrize("forged", ["é中", "\ud800"])
def test_non_ascii_mac_is_rejected(forged: str) -> None:
    with pytest.raises(WorkerExecutionOwnershipRevocationAuthorizationRejectedError):
        verify_worker_execution_ownership_revocation_authorization_mac(_authorization(forged), trust=_TRUST)
