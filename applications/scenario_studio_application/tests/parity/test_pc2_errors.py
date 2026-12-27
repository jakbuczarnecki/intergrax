# © Artur Czarnecki. All rights reserved.

"""PC-2: one corpus of invalid inputs, one ``sfx.error`` (code and pointer) on every door."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agents.scenario_factory.services import MAX_INPUT_BYTES
from agents.scenario_factory.services.operations import SERVICE_CATALOG, build_service_layer
from agents.scenario_factory.services.ports import SfxPorts
from agents.scenario_factory.tests.parity.samples import encode, sample

from scenario_studio_application.tests.parity.doors import cli_command, via_api, via_cli, via_mcp
from scenario_studio_application.tests.support import principal

pytestmark = pytest.mark.unit

_OPERATIONS = [item.operation_id for item in SERVICE_CATALOG.operations]
_Build = Callable[[dict[str, Any]], bytes]

#: rule -> (input made from the valid sample, expected code, expected pointer or None for "any").
_CORPUS: dict[str, tuple[_Build, str, str | None]] = {
    "empty": (lambda _: b"", "sfx.canonical.invalid_json", ""),
    "truncated": (lambda _: b"{", "sfx.canonical.invalid_json", ""),
    "array": (lambda _: b"[]", "sfx.validation.not_object", ""),
    "scalar": (lambda _: b'"x"', "sfx.validation.not_object", ""),
    "duplicate_member": (lambda _: b'{"a": 1, "a": 1}', "sfx.canonical.duplicate_key", ""),
    "not_a_number": (lambda _: b'{"a": NaN}', "sfx.canonical.invalid_value", ""),
    "too_large": (lambda _: b" " * (MAX_INPUT_BYTES + 1), "sfx.input.too_large", ""),
    "unknown_member": (lambda data: encode({**data, "zz_unknown": 1}), "sfx.validation.failed", None),
    "wrong_type": (lambda data: encode({**data, "workspace_id": 12345}), "sfx.validation.failed", "/workspace_id"),
}


def _errors(operation_id: str, content: Callable[[str], bytes], tmp_path: Path) -> list[dict[str, Any]]:
    layer = build_service_layer(SfxPorts())
    bodies = [
        via_api(layer, operation_id, content("STUDIO"), principal()),
        via_mcp(layer, operation_id, content("MCP"), principal()),
    ]
    if cli_command(operation_id) is not None:
        bodies.append(via_cli(operation_id, content("CLI"), tmp_path))
    return bodies


@pytest.mark.parametrize("rule", sorted(_CORPUS))
@pytest.mark.parametrize("operation_id", _OPERATIONS)
def test_an_invalid_input_gives_one_error(operation_id: str, rule: str, tmp_path: Path) -> None:
    build, code, pointer = _CORPUS[rule]

    bodies = _errors(operation_id, lambda door: build(sample(operation_id, door)), tmp_path)  # type: ignore[arg-type]

    assert all(body == bodies[0] for body in bodies), bodies
    assert bodies[0]["sfx.error"]["code"] == code
    assert pointer is None or bodies[0]["sfx.error"]["pointer"] == pointer


@pytest.mark.parametrize("operation_id", _OPERATIONS)
def test_input_that_is_not_unicode_gives_one_error(operation_id: str, tmp_path: Path) -> None:
    """MCP has no entry: tool content is a JSON string, the protocol cannot carry non-UTF-8 bytes."""
    layer = build_service_layer(SfxPorts())
    content = b'{"a": "\xff"}'
    bodies = [via_api(layer, operation_id, content, principal())]
    if cli_command(operation_id) is not None:
        bodies.append(via_cli(operation_id, content, tmp_path))

    assert all(body["sfx.error"]["code"] == "sfx.canonical.invalid_json" for body in bodies), bodies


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
