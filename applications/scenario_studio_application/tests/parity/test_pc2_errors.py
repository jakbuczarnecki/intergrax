# © Artur Czarnecki. All rights reserved.

"""PC-2: one corpus of invalid inputs, one ``sfx.error`` (code and pointer) on every door.

A command tool of MCP takes named arguments, so an input that is not an object cannot be sent
there. A repeated member can, but only as raw HTTP text: ``tests/host/test_mcp_raw_calls.py``.
The CLI reads files only for its offline operations; for every other operation it refuses before
the file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory import contracts as c
from agents.scenario_factory.services import MAX_INPUT_BYTES
from agents.scenario_factory.services.operations import COMMAND_TYPES, SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.design import offline_allowed
from agents.scenario_factory.tests.parity.samples import WORKSPACE, encode, sample

from scenario_studio_application.tests.parity.doors import mcp_can_send, via_api, via_cli, via_mcp
from scenario_studio_application.tests.support import members, principal

pytestmark = pytest.mark.unit

_OPERATIONS = [item.operation_id for item in SERVICE_CATALOG.operations]
_Build = Callable[[dict[str, Any]], bytes]

#: rule -> (input made from the valid sample, expected code, expected pointer or None for "any").
CORPUS: dict[str, tuple[_Build, str, str | None]] = {
    "empty": (lambda _: b"", "sfx.canonical.invalid_json", ""),
    "truncated": (lambda _: b"{", "sfx.canonical.invalid_json", ""),
    "too_many_digits": (lambda _: b'{"a": ' + b"1" * 5000 + b"}", "sfx.canonical.invalid_json", ""),
    "array": (lambda _: b"[]", "sfx.validation.not_object", ""),
    "scalar": (lambda _: b'"x"', "sfx.validation.not_object", ""),
    "duplicate_member": (lambda _: b'{"a": 1, "a": 1}', "sfx.canonical.duplicate_key", ""),
    "not_a_number": (lambda _: b'{"a": NaN}', "sfx.canonical.invalid_value", ""),
    "beyond_a_double": (lambda _: b'{"a": 1e400}', "sfx.canonical.invalid_value", ""),
    "too_large": (lambda _: b" " * (MAX_INPUT_BYTES + 1), "sfx.input.too_large", ""),
    "unknown_member": (lambda data: encode({**data, "zz_unknown": 1}), "sfx.validation.failed", None),
    "wrong_type": (lambda data: encode({**data, _scope_member(data): 12345}), "sfx.validation.failed", None),
}
#: Operations whose loader is the command or artifact parser; a sealed request has its family code.
_PARSED = {
    item.operation_id
    for item in SERVICE_CATALOG.operations
    if item.operation_id not in COMMAND_TYPES or not issubclass(COMMAND_TYPES[item.operation_id], c.SfxRecord)
}


def _scope_member(data: dict[str, Any]) -> str:
    return "workspace_id" if "workspace_id" in data else "tenant_id"


def _errors(operation_id: str, content: Callable[[str], bytes], tmp_path: Path) -> list[dict[str, Any]]:
    """Bodies of the doors that can carry the input."""
    layer = build_service_layer(SfxPorts(memberships=members()))
    bodies = [via_api(layer, operation_id, content("STUDIO"), principal(), workspace=WORKSPACE)]
    if mcp_can_send(operation_id, content("MCP")):
        bodies.append(via_mcp(layer, operation_id, content("MCP"), principal(), workspace=WORKSPACE))
    if offline_allowed(SERVICE_CATALOG.get(operation_id)):
        bodies.append(via_cli(operation_id, content("CLI"), tmp_path))
    return bodies


@pytest.mark.parametrize("rule", sorted(CORPUS))
@pytest.mark.parametrize("operation_id", _OPERATIONS)
def test_an_invalid_input_gives_one_error(operation_id: str, rule: str, tmp_path: Path) -> None:
    build, code, pointer = CORPUS[rule]

    bodies = _errors(operation_id, lambda door: build(sample(operation_id, door)), tmp_path)  # type: ignore[arg-type]

    assert all(body == bodies[0] for body in bodies), bodies
    assert bodies[0]["sfx.error"]["code"].startswith("sfx.")
    if operation_id in _PARSED or rule == "too_large":
        assert bodies[0]["sfx.error"]["code"] == code
    if operation_id in _PARSED:
        assert pointer is None or bodies[0]["sfx.error"]["pointer"] == pointer
        if rule == "wrong_type":
            assert bodies[0]["sfx.error"]["pointer"] == "/workspace_id"


@pytest.mark.parametrize("operation_id", sorted(set(_OPERATIONS) - {"sfx.validate", "sfx.show", "sfx.canonicalize"}))
def test_the_cli_refuses_a_shared_operation_whatever_the_input(operation_id: str, tmp_path: Path) -> None:
    body = via_cli(operation_id, b"{", tmp_path)

    assert body["sfx.error"]["code"] == "sfx.policy.offline_forbidden"


@pytest.mark.parametrize("operation_id", _OPERATIONS)
def test_input_that_is_not_unicode_gives_one_error(operation_id: str, tmp_path: Path) -> None:
    """MCP has no entry: a tool argument is a JSON value, the protocol cannot carry non-UTF-8 bytes."""
    layer = build_service_layer(SfxPorts(memberships=members()))
    content = b'{"a": "\xff"}'
    bodies = [via_api(layer, operation_id, content, principal(), workspace=WORKSPACE)]
    if offline_allowed(SERVICE_CATALOG.get(operation_id)):
        bodies.append(via_cli(operation_id, content, tmp_path))

    assert all(body == bodies[0] for body in bodies), bodies
    if operation_id in _PARSED:
        assert bodies[0]["sfx.error"]["code"] == "sfx.canonical.invalid_json"


_ARTIFACT_RULES: dict[str, tuple[_Build, str]] = {
    "schema_missing": (
        lambda data: encode({k: v for k, v in data.items() if k != "schema_version"}),
        "sfx.validation.schema_missing",
    ),
    "schema_unknown": (
        lambda data: encode({**data, "schema_version": "sfx.nothing.v1"}),
        "sfx.validation.schema_unknown",
    ),
    "digest_mismatch": (
        lambda data: encode({**data, "canonical_digest": "sha256:" + "f" * 64}),
        "sfx.canonical.digest_mismatch",
    ),
    "other_tenant": (lambda data: encode(data), "sfx.policy.tenant_mismatch"),
}


@pytest.mark.parametrize("rule", sorted(_ARTIFACT_RULES))
@pytest.mark.parametrize("operation_id", ["sfx.validate", "sfx.show"])
def test_an_artifact_rule_gives_one_error(operation_id: str, rule: str, tmp_path: Path) -> None:
    build, code = _ARTIFACT_RULES[rule]
    layer = build_service_layer(SfxPorts())
    content = build(sample(operation_id, "STUDIO"))
    tenant = "tenant-b" if rule == "other_tenant" else "tenant-a"
    caller = principal(tenant_id=tenant)

    bodies = [
        via_api(layer, operation_id, content, caller),
        via_mcp(layer, operation_id, content, caller),
        via_cli(operation_id, content, tmp_path, "--tenant", tenant),
    ]

    assert all(body == bodies[0] for body in bodies), bodies
    assert bodies[0]["sfx.error"]["code"] == code
