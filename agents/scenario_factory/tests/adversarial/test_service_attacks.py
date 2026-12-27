# © Artur Czarnecki. All rights reserved.

"""Secret echo in the typed errors every door renders from the service layer."""

from __future__ import annotations

import json
import logging

import pytest

from agents.scenario_factory.services import SfxError
from agents.scenario_factory.tests.adversarial.synthetic import credential
from agents.scenario_factory.tests.services.test_service_layer import invoke, ref1_bytes

pytestmark = pytest.mark.unit


def _document(attack: str, secret: str) -> bytes:
    if attack == "unknown_field_value":
        return ref1_bytes(note=secret)
    if attack == "wrong_type_value":
        return ref1_bytes(success_criteria=secret)
    if attack == "unknown_field_name":
        return ref1_bytes(**{secret: "x"})
    member = json.dumps(secret)
    return f"{{{member}: 1, {member}: 2}}".encode()


# EXPECTED FAILURE for the two member-name cases (finding F6): pointer and message echo the name.
@pytest.mark.parametrize(
    "attack",
    ["unknown_field_value", "wrong_type_value", "unknown_field_name", "duplicate_member_name"],
)
def test_a_refusal_never_echoes_a_credential(attack: str, caplog: pytest.LogCaptureFixture) -> None:
    secret = credential()
    caplog.set_level(logging.DEBUG)

    with pytest.raises(SfxError) as caught:
        invoke("sfx.validate", _document(attack, secret))

    assert secret not in json.dumps(caught.value.payload())
    assert secret not in str(caught.value)
    assert secret not in caplog.text
