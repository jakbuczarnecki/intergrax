# © Artur Czarnecki. All rights reserved.

"""CON-R2-03: schema parity, provenance, rights, secret refusal and tenant isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agents.scenario_factory.canonical import canonical_digest
from agents.scenario_factory.intake import (
    IntakeRefusalCode,
    IntakeRefused,
    IntakeScope,
    SourceIntakeManifest,
    SourceIntakeService,
    SourceRecord,
    require_released_source,
)

from .support import SCOPE, MarkerScannerDouble, content_store, run_intake, upload

_SCHEMA = (
    Path(__file__).resolve().parents[4]
    / "docs/project/maintainers/qualification/scenario_factory_x/design/schemas/proposed"
    / "sfx.source_intake_manifest.v1.schema.json"
)


def test_model_fields_and_enums_match_the_design_schema() -> None:
    design = json.loads(_SCHEMA.read_text(encoding="utf-8"))
    item = design["properties"]["sources"]["items"]

    assert set(SourceIntakeManifest.model_fields) == set(design["properties"])
    assert set(SourceRecord.model_fields) == set(item["properties"])
    required = {name for name, spec in SourceRecord.model_fields.items() if spec.is_required()}
    assert required == set(item["required"])
    model = SourceRecord.model_json_schema(mode="validation")["properties"]
    for name, spec in item["properties"].items():
        if "enum" in spec:
            assert model[name]["enum"] == spec["enum"]


def test_accepted_source_records_provenance_classification_and_digest() -> None:
    manifest = run_intake(upload(retention_policy_ref="retention/lab-30d")).manifest
    (source,) = manifest.sources

    assert (manifest.tenant_id, manifest.workspace_id, manifest.mission_id) == (
        "tenant-a",
        "ws-1",
        "mission-ref-1",
    )
    assert source.origin == "REF-1 synthetic generator"
    assert source.data_classification == "SYNTHETIC_LAB"
    assert source.validation_status == "SCAN_PASS"
    assert source.artifact_ref is not None
    assert manifest.canonical_digest == canonical_digest(manifest)
    assert "integration_ref" not in manifest.model_dump(mode="json")["sources"][0]
    assert b"synthetic invoice" not in manifest.model_dump_json().encode()


@pytest.mark.parametrize("classification", ["PUBLIC", "INTERNAL", "CONFIDENTIAL", "PERSONAL", ""])
def test_non_synthetic_source_is_refused_before_screening_and_storage(classification: str) -> None:
    scanner = MarkerScannerDouble()
    with pytest.raises(IntakeRefused) as refused:
        run_intake(upload(data_classification=classification), scanner=scanner)

    assert refused.value.code is IntakeRefusalCode.NOT_SYNTHETIC
    assert scanner.calls == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"origin": "   "},
        {"allowed_use_scope": "PRODUCTION"},
        {"source_kind": "EXE"},
        {"source_id": "not an identifier"},
    ],
)
def test_invalid_provenance_or_rights_are_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(IntakeRefused) as refused:
        run_intake(upload(**overrides))

    assert refused.value.code is IntakeRefusalCode.INVALID_SOURCE


def _secrets() -> list[str]:
    # Assembled at run time so that no secret-shaped literal is committed.
    return [
        "gh" + "p_" + "a1B2" * 10,
        "https://user:" + "hunter2" + "@example.test/export",
        "https://example.test/export?api_" + "key=abc",
    ]


@pytest.mark.parametrize("secret", _secrets())
def test_secret_value_is_refused_and_not_echoed(secret: str) -> None:
    with pytest.raises(IntakeRefused) as refused:
        run_intake(upload(origin=secret))
    assert refused.value.code is IntakeRefusalCode.SECRET_VALUE
    assert secret not in str(refused.value)

    valid = run_intake(upload()).manifest.model_dump(mode="json")
    valid["sources"][0]["origin"] = secret
    with pytest.raises(ValidationError) as invalid:
        SourceIntakeManifest.model_validate(valid)
    assert secret not in str(invalid.value)


def test_requested_scope_of_another_tenant_is_refused() -> None:
    scanner = MarkerScannerDouble()
    service = SourceIntakeService(content_store=content_store(), scanner=scanner)
    other = IntakeScope(tenant_id="tenant-b", workspace_id=SCOPE.workspace_id, mission_id=SCOPE.mission_id)

    with pytest.raises(IntakeRefused) as refused:
        service.intake(authorized=SCOPE, requested=other, uploads=[upload()])

    assert refused.value.code is IntakeRefusalCode.TENANT_MISMATCH
    assert scanner.calls == 0


def test_released_source_is_visible_only_to_its_tenant_and_workspace() -> None:
    manifest = run_intake(upload()).manifest
    found = require_released_source(manifest, tenant_id="tenant-a", workspace_id="ws-1", source_id="src-1")
    assert found.source_id == "src-1"

    for tenant_id, workspace_id in (("tenant-b", "ws-1"), ("tenant-a", "ws-2")):
        with pytest.raises(IntakeRefused) as refused:
            require_released_source(manifest, tenant_id=tenant_id, workspace_id=workspace_id, source_id="src-1")
        assert refused.value.code is IntakeRefusalCode.TENANT_MISMATCH


def test_quarantined_source_is_never_released() -> None:
    manifest = run_intake(upload(), scanner=None).manifest

    with pytest.raises(IntakeRefused) as refused:
        require_released_source(manifest, tenant_id="tenant-a", workspace_id="ws-1", source_id="src-1")

    assert refused.value.code is IntakeRefusalCode.NOT_RELEASED


def test_scan_pass_without_artifact_reference_is_invalid() -> None:
    record = run_intake(upload()).manifest.sources[0].model_dump(mode="json")
    record.pop("artifact_ref")

    with pytest.raises(ValidationError):
        SourceRecord.model_validate(record)


def test_released_bytes_are_stored_only_under_the_caller_scope() -> None:
    store = content_store()
    digest = run_intake(upload(), store=store).manifest.sources[0].content_digest

    assert list(store.stored) == [("tenant-a", "ws-1", digest)]
