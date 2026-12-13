# © Artur Czarnecki. All rights reserved.

"""A non-ASCII signature is a refusal (False), not an unhandled TypeError."""

from __future__ import annotations

import pytest
from intergrax.runtime.security.critical_action_signing import (
    CriticalActionKind,
    CriticalActionPayload,
    sign_critical_action,
    verify_critical_action_signature,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _payload() -> CriticalActionPayload:
    return CriticalActionPayload(
        action_id="a-1",
        action_kind=CriticalActionKind.SECURITY_CONFIG_CHANGE,
        tenant_id="t-1",
        actor_id="actor",
        resource="res",
    )


def test_valid_signature_still_verifies() -> None:
    signature = sign_critical_action(secret="s3cret", payload=_payload())
    assert verify_critical_action_signature(secret="s3cret", payload=_payload(), signature=signature)


@pytest.mark.parametrize("forged", ["é中", "\ud800"])
def test_non_ascii_signature_is_refused(forged: str) -> None:
    signature = sign_critical_action(secret="s3cret", payload=_payload())
    tampered = signature.model_copy(update={"signature": forged})
    assert verify_critical_action_signature(secret="s3cret", payload=_payload(), signature=tampered) is False
