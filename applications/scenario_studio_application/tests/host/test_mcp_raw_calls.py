# © Artur Czarnecki. All rights reserved.

"""PC-2 for the text of an MCP call: what the transport would quietly accept is refused as on the API."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from scenario_studio_application.serving.api_v1 import route_path
from scenario_studio_application.tests.host.test_hostile_tokens import client as client  # the started host
from scenario_studio_application.tests.host.test_hostile_tokens import over_mcp, signed_token

pytestmark = pytest.mark.unit

_MEMBERS = '"workspace_id": "workspace-a", "scenario_id": "ref1"'
#: rule -> the text of the input, the code of the refusal.
_TEXTS = {
    "repeated_member": ('{"scenario_id": "other", ' + _MEMBERS + "}", "sfx.canonical.duplicate_key"),
    "repeated_unknown_member": ('{"zz": 1, "zz": 2, ' + _MEMBERS + "}", "sfx.canonical.duplicate_key"),
    "not_a_number": ('{"zz": NaN, ' + _MEMBERS + "}", "sfx.canonical.invalid_value"),
    "beyond_a_double": ('{"zz": -1e400, ' + _MEMBERS + "}", "sfx.canonical.invalid_value"),
}


def _body(answer: dict[str, Any]) -> dict[str, Any]:
    return json.loads(answer["result"]["content"][0]["text"])


@pytest.mark.parametrize("rule", sorted(_TEXTS))
def test_a_command_text_is_refused_as_on_the_api(client: TestClient, rule: str) -> None:
    text, code = _TEXTS[rule]
    token = signed_token()

    over_api = client.post(
        route_path("sfx.lifecycle_read"), content=text.encode(), headers={"Authorization": f"Bearer {token}"}
    ).json()
    answer = over_mcp(client, token, '{"name": "sfx_lifecycle_read", "arguments": ' + text + "}")

    assert over_api["sfx.error"]["code"] == code
    assert _body(answer) == over_api


@pytest.mark.parametrize(
    "call",
    [
        '{"name": "sfx_validate", "arguments": {"content": "[]", "content": "{}"}}',
        '{"name": "sfx_show", "name": "sfx_validate", "arguments": {"content": "{}"}}',
        '{"name": "sfx_validate", "arguments": {"content": "[]"}, "arguments": {"content": "{}"}}',
    ],
)
def test_no_part_of_a_call_is_sent_twice(client: TestClient, call: str) -> None:
    assert _body(over_mcp(client, signed_token(), call))["sfx.error"]["code"] == "sfx.canonical.duplicate_key"


def test_a_repeated_member_does_not_pass_the_caller_check(client: TestClient) -> None:
    call = '{"name": "sfx_validate", "arguments": {"content": "{}", "content": "{}"}}'

    answer = json.dumps(over_mcp(client, "no-token", call))

    assert "sfx.error" not in answer
    assert "MCP_PRINCIPAL_REQUIRED" in answer


def test_a_member_repeated_only_inside_the_content_is_judged_by_the_operation(client: TestClient) -> None:
    call = json.dumps({"name": "sfx_validate", "arguments": {"content": '{"a": 1, "a": 2}'}})

    body = _body(over_mcp(client, signed_token(), call))

    assert body["sfx.error"]["code"] == "sfx.canonical.duplicate_key"
