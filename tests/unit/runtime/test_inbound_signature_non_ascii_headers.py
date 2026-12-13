# © Artur Czarnecki. All rights reserved.

"""Non-ASCII signature headers are refused with ValueError, never an unhandled TypeError."""

from __future__ import annotations

import time

import pytest
from intergrax.runtime.interactions.verification.slack_signature import SlackSignatureVerifier
from intergrax.runtime.interactions.verification.teams_signature import TeamsSignatureVerifier

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_BAD = ["v0=é中", "v0=\ud800"]


@pytest.mark.parametrize("signature", _BAD)
def test_slack_non_ascii_signature_is_refused(signature: str) -> None:
    verifier = SlackSignatureVerifier(signing_secret="s3cret", enabled=True)
    with pytest.raises(ValueError, match="invalid Slack signature"):
        verifier.verify(
            headers={
                "X-Slack-Request-Timestamp": str(int(time.time())),
                "X-Slack-Signature": signature,
            },
            body=b"{}",
        )


@pytest.mark.parametrize("authorization", ["é中", "HMACSHA256 \ud800"])
def test_teams_non_ascii_authorization_is_refused(authorization: str) -> None:
    verifier = TeamsSignatureVerifier(security_token="tok", enabled=True)
    with pytest.raises(ValueError, match="invalid Teams signature"):
        verifier.verify(headers={"Authorization": authorization}, body=b"{}")
