# © Artur Czarnecki. All rights reserved.

"""Product source of the immutable runtime policy bundle: file path plus digest provenance (EC-05)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.contracts.runtime_policy_bundle import PolicyBundleRule, build_immutable_runtime_policy_bundle

from governed_contractor_application.host.runtime_policy_bundle_source import (
    load_runtime_policy_bundle_from_path,
)
from governed_contractor_application.host.settings import GovernedContractorBackendSettings

pytestmark = pytest.mark.unit

_PATH_ENV = "GOVERNED_CONTRACTOR_RUNTIME_POLICY_BUNDLE_PATH"
_DIGEST_ENV = "GOVERNED_CONTRACTOR_RUNTIME_POLICY_BUNDLE_DIGEST"


def _bundle():
    return build_immutable_runtime_policy_bundle(
        bundle_id="ec05-bundle",
        version="7",
        rules=(PolicyBundleRule(rule_id="r1", effect="allow", match_action="CREATE_EXTERNAL_WORK"),),
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _write(path: Path, document: dict[str, object]) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_loads_bundle_with_id_revision_and_digest(tmp_path: Path) -> None:
    bundle = _bundle()
    path = _write(tmp_path / "bundle.json", json.loads(bundle.model_dump_json()))
    loaded = load_runtime_policy_bundle_from_path(path, expected_digest=bundle.canonical_digest)
    assert loaded == bundle
    assert (loaded.bundle_id, loaded.version) == ("ec05-bundle", "7")


def test_missing_file_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        load_runtime_policy_bundle_from_path(tmp_path / "absent.json")


def test_unreadable_document_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable"):
        load_runtime_policy_bundle_from_path(path)


def test_tampered_content_fails_closed(tmp_path: Path) -> None:
    document = json.loads(_bundle().model_dump_json())
    document["version"] = "8"
    with pytest.raises(ValueError, match="does not match its content"):
        load_runtime_policy_bundle_from_path(_write(tmp_path / "t.json", document))


def test_missing_digest_fails_closed(tmp_path: Path) -> None:
    document = json.loads(_bundle().model_dump_json())
    document["canonical_digest"] = ""
    with pytest.raises(ValueError, match="requires a canonical_digest"):
        load_runtime_policy_bundle_from_path(_write(tmp_path / "m.json", document))


def test_pinned_digest_mismatch_fails_closed(tmp_path: Path) -> None:
    path = _write(tmp_path / "b.json", json.loads(_bundle().model_dump_json()))
    with pytest.raises(ValueError, match="pinned digest"):
        load_runtime_policy_bundle_from_path(path, expected_digest="sha256:" + "0" * 64)


def test_settings_from_env_load_the_bundle_and_reject_a_wrong_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bundle = _bundle()
    path = _write(tmp_path / "bundle.json", json.loads(bundle.model_dump_json()))
    monkeypatch.setenv(_PATH_ENV, str(path))
    monkeypatch.setenv(_DIGEST_ENV, bundle.canonical_digest)
    assert GovernedContractorBackendSettings.from_env().runtime_policy_bundle == bundle
    monkeypatch.setenv(_DIGEST_ENV, "sha256:" + "1" * 64)
    with pytest.raises(ValueError, match="pinned digest"):
        GovernedContractorBackendSettings.from_env()


def test_settings_without_a_path_have_no_bundle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_PATH_ENV, raising=False)
    monkeypatch.delenv(_DIGEST_ENV, raising=False)
    assert GovernedContractorBackendSettings.from_env().runtime_policy_bundle is None


def test_digest_without_path_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_PATH_ENV, raising=False)
    monkeypatch.setenv(_DIGEST_ENV, "sha256:" + "2" * 64)
    with pytest.raises(ValueError, match="requires"):
        GovernedContractorBackendSettings.from_env()


def test_production_runtime_rejects_unpaired_or_mismatched_injected_authority() -> None:
    from unittest.mock import MagicMock

    from intergrax.runtime.policy.runtime_policy_bundle_evaluator import RuntimePolicyBundleEvaluator

    from governed_contractor_application.host.production_external_work_composition import (
        build_governed_external_work_production_runtime,
    )

    bundle = _bundle()
    other = build_immutable_runtime_policy_bundle(
        bundle_id="other",
        version="1",
        rules=(),
        issued_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    common = {
        "tenant_id": "t",
        "workspace_id": "w",
        "principal_id": "p",
        "task_scope": MagicMock(),
        "capabilities": MagicMock(),
        "policy_bundle": bundle,
        "collaborative_work_repositories": MagicMock(),
        "execution_store": MagicMock(),
        "receipt_store": MagicMock(),
        "bundle_store": MagicMock(),
        "continuation_store": MagicMock(),
        "provider_invocation_store": MagicMock(),
    }
    with pytest.raises(ValueError, match="together or not at all"):
        build_governed_external_work_production_runtime(MagicMock(), authorization_boundary=MagicMock(), **common)
    with pytest.raises(ValueError, match="together or not at all"):
        build_governed_external_work_production_runtime(
            MagicMock(), policy_evaluator=RuntimePolicyBundleEvaluator(bundle), **common
        )
    with pytest.raises(ValueError, match="does not match policy_bundle"):
        build_governed_external_work_production_runtime(
            MagicMock(),
            authorization_boundary=MagicMock(),
            policy_evaluator=RuntimePolicyBundleEvaluator(other),
            **common,
        )
