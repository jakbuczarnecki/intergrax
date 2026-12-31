# © Artur Czarnecki. All rights reserved.

"""Service layer: catalog digests, typed errors, mode policy, tenant isolation (REF-1)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agents.scenario_factory.canonical import canonical_json_bytes
from agents.scenario_factory.contracts import ActorKind, BusinessProblemStatement, Door, SfxRecord
from agents.scenario_factory.services import (
    CORE_CATALOG,
    LEVELS,
    CredentialKind,
    OperationHandler,
    SfxError,
    SfxOperation,
    SfxPolicyError,
    SfxRequestContext,
    SfxResult,
    SfxServiceLayer,
    effective_ceiling,
    offline_context,
)
from agents.scenario_factory.services.layer import CORE_HANDLERS

pytestmark = pytest.mark.unit

OPERATIONS = ("sfx.validate", "sfx.show", "sfx.canonicalize")


def ref1_record(tenant_id: str = "tenant-a") -> BusinessProblemStatement:
    return BusinessProblemStatement.sealed(
        tenant_id=tenant_id,
        workspace_id="ws-1",
        work_item_id="wi-1",
        scenario_id="ref-1",
        artifact_id="bps-ref-1",
        version=1,
        created_at="2026-12-27T10:00:00Z",
        created_by={"principal_id": "user-1", "actor_kind": "HUMAN"},
        problem_text_untrusted="Match supplier invoices to purchase orders.",
        language="en",
        domain="accounts payable",
        business_objective="Accept correct matches only.",
        data_classification="INTERNAL",
        source_door="CLI",
    )


def ref1_bytes(**overrides: Any) -> bytes:
    data = json.loads(ref1_record().model_dump_json())
    data.update(overrides)
    return json.dumps(data).encode()


def invoke(operation: str, content: bytes, context: SfxRequestContext | None = None):
    return SfxServiceLayer().invoke(operation, content, context or offline_context())


def error_of(operation: str, content: bytes, context: SfxRequestContext | None = None) -> SfxError:
    with pytest.raises(SfxError) as caught:
        invoke(operation, content, context)
    return caught.value


def test_catalog_digests_are_stable_and_order_independent() -> None:
    rebuilt = type(CORE_CATALOG)(
        catalog_version=CORE_CATALOG.catalog_version,
        operations=tuple(reversed(CORE_CATALOG.operations)),
    )
    assert rebuilt.digest() == CORE_CATALOG.digest()
    assert [item.digest() for item in rebuilt.operations] == [item.digest() for item in CORE_CATALOG.operations]
    assert all(set(item.modes) == {"MANUAL", "ASSISTED"} and item.level == "L0" for item in CORE_CATALOG.operations)


def test_extending_the_catalog_changes_its_digest_and_refuses_duplicates() -> None:
    added = SfxOperation(
        operation_id="sfx.later", level="L2", modes=("MANUAL",), offline=False, writes_shared_state=True
    )
    assert CORE_CATALOG.extended(added).digest() != CORE_CATALOG.digest()
    with pytest.raises(ValueError):
        CORE_CATALOG.extended(CORE_CATALOG.operations[0])
    with pytest.raises(ValueError):
        SfxServiceLayer(catalog=CORE_CATALOG.extended(added))


def test_valid_artifact_is_validated_shown_and_canonicalized() -> None:
    record = ref1_record()
    content = ref1_bytes()
    assert invoke("sfx.validate", content).canonical_digest == record.canonical_digest
    assert invoke("sfx.show", content).record == json.loads(record.model_dump_json())
    assert invoke("sfx.canonicalize", content).canonical_bytes == canonical_json_bytes(record)


def test_canonicalize_ignores_the_stored_digest_and_validate_does_not() -> None:
    wrong = ref1_bytes(canonical_digest="sha256:" + "1" * 64)
    assert error_of("sfx.validate", wrong).code == "sfx.canonical.digest_mismatch"
    assert invoke("sfx.canonicalize", wrong).canonical_digest == ref1_record().canonical_digest


@pytest.mark.parametrize(
    ("content", "code", "pointer"),
    [
        (b"{", "sfx.canonical.invalid_json", ""),
        (b'{"a":1,"a":2}', "sfx.canonical.duplicate_key", ""),
        (b"[]", "sfx.validation.not_object", ""),
        (b"{}", "sfx.validation.schema_missing", "/schema_version"),
        (b'{"schema_version":"sfx.unknown.v1"}', "sfx.validation.schema_unknown", "/schema_version"),
        (ref1_bytes(language="english"), "sfx.validation.failed", "/language"),
        (ref1_bytes(unexpected=1), "sfx.validation.failed", ""),
    ],
)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_identical_invalid_input_gives_one_error(operation: str, content: bytes, code: str, pointer: str) -> None:
    first, second = error_of(operation, content), error_of(operation, content)
    assert (first.code, first.pointer) == (second.code, second.pointer) == (code, pointer)


def test_oversized_input_is_refused() -> None:
    assert error_of("sfx.validate", b" " * (5 * 1024 * 1024 + 1)).code == "sfx.input.too_large"


def test_unknown_operation_is_refused() -> None:
    assert error_of("sfx.run", ref1_bytes()).code == "sfx.operation.unknown"


@pytest.mark.parametrize("door", ["STUDIO", "CLI", "MCP", "IDE"])
@pytest.mark.parametrize("credential", ["NONE", "API_KEY", "IDP_BEARER"])
@pytest.mark.parametrize("actor_kind", ["HUMAN", "AGENT", "SYSTEM"])
def test_a_mode_never_raises_the_authority_level(door: Door, credential: CredentialKind, actor_kind: ActorKind) -> None:
    ceilings = {
        mode: effective_ceiling(SfxRequestContext(door=door, credential=credential, actor_kind=actor_kind, mode=mode))
        for mode in ("MANUAL", "ASSISTED")
    }
    assert ceilings["ASSISTED"] == ceilings["MANUAL"]
    if door == "CLI" or credential != "IDP_BEARER" or actor_kind != "HUMAN":
        assert LEVELS.index(ceilings["MANUAL"]) <= LEVELS.index("L1")


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"mode": "BOUNDED_AUTONOMOUS"}, "sfx.policy.mode_not_available"),
        ({"mode": "OTHER"}, "sfx.policy.mode_unknown"),
        ({"requested_level": "L2"}, "sfx.policy.authority_exceeded"),
        ({"requested_level": "L3"}, "sfx.policy.l3_forbidden"),
        ({"requested_level": "L9"}, "sfx.policy.level_unknown"),
    ],
)
@pytest.mark.parametrize("operation", OPERATIONS)
def test_offline_refusals(operation: str, overrides: dict[str, str], code: str) -> None:
    assert error_of(operation, ref1_bytes(), offline_context(**overrides)).code == code


def test_offline_never_runs_a_shared_state_or_l2_operation() -> None:
    added = SfxOperation(
        operation_id="sfx.later", level="L2", modes=("MANUAL",), offline=False, writes_shared_state=True
    )
    calls: list[bytes] = []

    def load(content: bytes) -> SfxRecord:
        calls.append(content)
        return ref1_record()

    def run(record: SfxRecord) -> SfxResult:
        return SfxResult("sfx.later", record.SCHEMA_ID, record.canonical_digest)

    handler = OperationHandler(load, run)
    layer = SfxServiceLayer(CORE_CATALOG.extended(added), {**CORE_HANDLERS, "sfx.later": handler})
    with pytest.raises(SfxPolicyError) as caught:
        layer.invoke("sfx.later", ref1_bytes(), offline_context())
    assert caught.value.code == "sfx.policy.offline_forbidden"
    assert not calls


def test_authenticated_door_needs_principal_and_tenant() -> None:
    content = ref1_bytes()
    assert error_of("sfx.validate", content, SfxRequestContext(door="MCP")).code == "sfx.policy.principal_required"
    context = SfxRequestContext(door="MCP", credential="IDP_BEARER")
    assert error_of("sfx.validate", content, context).code == "sfx.policy.tenant_required"


@pytest.mark.parametrize("operation", OPERATIONS)
def test_another_tenant_is_refused(operation: str) -> None:
    context = SfxRequestContext(door="MCP", credential="IDP_BEARER", tenant_id="tenant-b")
    assert error_of(operation, ref1_bytes(), context).code == "sfx.policy.tenant_mismatch"
    assert error_of(operation, ref1_bytes(), offline_context(tenant_id="tenant-b")).code == "sfx.policy.tenant_mismatch"


def test_the_texts_of_nested_named_values_grow_with_the_input() -> None:
    from agents.scenario_factory.services.layer import _texts

    def nested(depth: int) -> object:
        node: object = "x"
        for _ in range(depth):
            node = {"name": "a", "key": "b", "label": "c", "value": node}
        return node

    counts = [sum(1 for _ in _texts(nested(depth), "note")) for depth in (10, 20, 40)]
    assert counts[2] - counts[1] == 2 * (counts[1] - counts[0])
