# © Artur Czarnecki. All rights reserved.

"""Unit tests for DG-001D R4 supervisor pre-engine failure qualification helpers."""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.integrations.contracts.base import IntegrationStatus
from scripts.proof import dg001d_r4_qualification_support as dg001d_r4_support
from scripts.proof import dg001d_r4_supervisor_failure_qualification as dg001d_r4_script
from scripts.proof.dg001d_r4_qualification_contracts import (
    ControlledFailingHostedApplicationEngineFactory,
    qualification_secret_sentinel,
)
from scripts.proof.dg001d_r4_qualification_support import (
    build_qualification_environment,
    evaluate_prerequisites,
    spawn_supervisor_child,
)

from local_workspace_application.host.environment_profile import (
    build_local_workspace_integration_profile,
)


def test_controlled_failing_engine_factory_raises_with_sentinel() -> None:
    factory = ControlledFailingHostedApplicationEngineFactory()
    with pytest.raises(RuntimeError) as exc_info:
        factory(MagicMock())
    assert qualification_secret_sentinel() in str(exc_info.value)


def test_build_qualification_environment_sets_observability_and_mongo(tmp_path: Path) -> None:
    environment = build_qualification_environment(
        marker="dg001d-r4-test",
        attempt_data_home=tmp_path,
        base_environment={},
        instance_id="dg001d-r4-instance-001",
    )
    assert environment["LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_ENABLED"] == "true"
    assert environment["LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_BACKEND"] == "elasticsearch"
    assert environment["LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND"] == "mongodb"
    assert environment["LOCAL_WORKSPACE_OBSERVABILITY_ENVIRONMENT"] == "dg001d-r4-test"
    assert environment["DG001D_R4_INSTANCE_ID"] == "dg001d-r4-instance-001"


def test_qualification_environment_uses_a_vector_store_the_strict_host_admits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = build_qualification_environment(
        marker="dg001d-r4-test",
        attempt_data_home=tmp_path,
        base_environment={"LOCAL_WORKSPACE_VECTOR_STORE": "inmemory"},
    )
    monkeypatch.setenv("LOCAL_WORKSPACE_VECTOR_STORE", environment["LOCAL_WORKSPACE_VECTOR_STORE"])
    vector_store = build_local_workspace_integration_profile().vector_store
    assert vector_store is not None
    assert vector_store.manifest.status is IntegrationStatus.STABLE
    assert environment["INTERGRAX_QDRANT_URL"] == "http://127.0.0.1:6333"


def test_qualification_environment_keeps_the_configured_qdrant_url(tmp_path: Path) -> None:
    environment = build_qualification_environment(
        marker="dg001d-r4-test",
        attempt_data_home=tmp_path,
        base_environment={"INTERGRAX_QDRANT_URL": "http://qdrant.example.invalid:6333"},
    )
    assert environment["INTERGRAX_QDRANT_URL"] == "http://qdrant.example.invalid:6333"


def test_evaluate_prerequisites_reports_backend_classes() -> None:
    status = evaluate_prerequisites(
        mongodb_uri="mongodb://example.invalid:27018/db",
        mongodb_database="intergrax_proofs",
        mongodb_collection="lkw_managed_workspaces",
        elasticsearch_url="http://127.0.0.1:9200",
        redis_url="redis://127.0.0.1:6379/0",
        qdrant_url="http://127.0.0.1:6333",
    )
    assert status.mongodb_uri_class == "mongodb+srv_or_standard_local"
    assert status.observability_backend == "elasticsearch"
    assert status.mongodb_database == "intergrax_proofs"
    assert status.mongodb_collection_authority == "lkw_managed_workspaces"
    assert isinstance(status.environment_ready, bool)


def test_environment_is_not_ready_when_only_qdrant_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    probed: list[str] = []

    def only_qdrant_down(url: str) -> bool:
        probed.append(url)
        return not url.startswith("http://qdrant.example.invalid:6333")

    monkeypatch.setattr(dg001d_r4_support, "tcp_reachable", lambda host, port: True)
    monkeypatch.setattr(dg001d_r4_support, "http_reachable", only_qdrant_down)
    status = evaluate_prerequisites(
        mongodb_uri="mongodb://127.0.0.1:27017",
        mongodb_database="db",
        mongodb_collection="collection",
        elasticsearch_url="http://127.0.0.1:9200",
        redis_url="redis://127.0.0.1:6379/0",
        qdrant_url="http://qdrant.example.invalid:6333",
    )
    assert "http://qdrant.example.invalid:6333/" in probed
    assert status.elasticsearch_reachable is True
    assert status.qdrant_reachable is False
    assert status.environment_ready is False


class _ChildStarted(Exception):
    """Stops the orchestrator at the point where the child would start."""


@pytest.mark.parametrize("configured", ["http://qdrant.example.invalid:6333", ""])
def test_preflight_probes_the_qdrant_url_the_child_receives(
    configured: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[str] = []
    child_urls: list[str] = []
    environment = {"INTERGRAX_QDRANT_URL": configured} if configured else {}

    def ready(**kwargs: str) -> SimpleNamespace:
        probed.append(kwargs["qdrant_url"])
        return SimpleNamespace(environment_ready=True)

    def child(child_environment: dict[str, str], **_kwargs: object) -> None:
        child_urls.append(child_environment["INTERGRAX_QDRANT_URL"])
        raise _ChildStarted

    monkeypatch.setattr(dg001d_r4_script, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        dg001d_r4_script,
        "resolve_proof_environment",
        lambda **_kwargs: SimpleNamespace(environment=dict(environment)),
    )
    monkeypatch.setattr(dg001d_r4_script, "evaluate_prerequisites", ready)
    monkeypatch.setattr(dg001d_r4_script, "spawn_supervisor_child", child)
    arguments = argparse.Namespace(attempt_id="preflight-url", ensure_redis=False, ensure_mongo_replica_set=False)
    with pytest.raises(_ChildStarted):
        dg001d_r4_script._orchestrate(arguments)
    assert probed == child_urls
    assert configured in ("", probed[0])


def test_qualification_environment_json_is_secret_free(tmp_path: Path) -> None:
    environment = build_qualification_environment(
        marker="dg001d-r4-test",
        attempt_data_home=tmp_path,
        base_environment={},
    )
    serialized = json.dumps(environment)
    assert qualification_secret_sentinel() not in serialized


def test_spawn_supervisor_child_uses_qualification_child_script(tmp_path: Path) -> None:
    captured_command: list[str] = []

    def _runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_command.extend(command)
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="SUPERVISOR_EXIT_KIND=supervisor_error\nSUPERVISOR_INSTANCE_ID=dg001d-r4-instance-001\n",
            stderr="",
        )

    evidence = spawn_supervisor_child(
        build_qualification_environment(
            marker="dg001d-r4-test",
            attempt_data_home=tmp_path,
            base_environment={},
        ),
        subprocess_runner=_runner,
    )
    assert captured_command
    assert (
        captured_command[1]
        .replace("\\", "/")
        .endswith(
            "scripts/proof/dg001d_r4_supervisor_child.py",
        )
    )
    assert evidence.exit_code == 1
    assert evidence.instance_id == "dg001d-r4-instance-001"


_CHILD_PASSWORD = "s3cretpass-sentinel"
_CHILD_API_KEY = "api-key-value-sentinel"


def _credential_environment() -> dict[str, str]:
    return {
        "INTERGRAX_MONGODB_URI": f"mongodb://operator:{_CHILD_PASSWORD}@127.0.0.1:27017/db",
        "OPENAI_API_KEY": _CHILD_API_KEY,
    }


def _assert_no_credentials_on_disk(directory: Path) -> None:
    for path in directory.rglob("*"):
        if path.is_file():
            content = path.read_text(encoding="utf-8")
            assert _CHILD_PASSWORD not in content, path.name
            assert _CHILD_API_KEY not in content, path.name


def test_reader_child_gets_the_environment_from_its_process_and_evidence_is_redacted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _credential_environment()
    calls: list[tuple[list[str], dict[str, object]]] = []
    payload = {
        "application_id": "app",
        "instance_id": _CHILD_API_KEY,
        "tenant_id": "t1",
        "problem_id": "p",
        "occurrence_id": "o",
        "subject_kind": "application_instance",
        "phase": "bootstrap",
        "reason_code": "reason",
        "exception_type": "TypeError",
        "occurrence_count": 1,
    }

    def _run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout=f"connecting {environment['INTERGRAX_MONGODB_URI']}\nREADER_RESULT={json.dumps(payload)}\n",
            stderr=f"rejected key {_CHILD_API_KEY} for mongodb://other:other-password-sentinel@db.invalid/x",
        )

    monkeypatch.setattr(dg001d_r4_script.subprocess, "run", _run)
    config = SimpleNamespace(evidence_dir=tmp_path, marker="marker")

    evidence = dg001d_r4_script._spawn_reader_subprocess(
        config=config, environment=environment, not_before=datetime.now(UTC)
    )

    assert evidence is not None
    assert evidence.instance_id == _CHILD_API_KEY  # parsed from the raw output
    [(command, kwargs)] = calls
    assert kwargs["env"] == environment
    assert _CHILD_PASSWORD not in " ".join(command)
    assert _CHILD_API_KEY not in " ".join(command)
    _assert_no_credentials_on_disk(tmp_path)
    recorded = (tmp_path / "reader_process.json").read_text(encoding="utf-8")
    assert "other-password-sentinel" not in recorded
    assert "mongodb://127.0.0.1:27017/db" in recorded


def test_orchestrator_writes_no_credentials_before_the_child_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def child(_environment: dict[str, str], **_kwargs: object) -> None:
        raise _ChildStarted

    monkeypatch.setattr(dg001d_r4_script, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        dg001d_r4_script,
        "resolve_proof_environment",
        lambda **_kwargs: SimpleNamespace(environment=_credential_environment()),
    )
    monkeypatch.setattr(
        dg001d_r4_script, "evaluate_prerequisites", lambda **_kwargs: SimpleNamespace(environment_ready=True)
    )
    monkeypatch.setattr(dg001d_r4_script, "spawn_supervisor_child", child)
    arguments = argparse.Namespace(attempt_id="no-secrets", ensure_redis=False, ensure_mongo_replica_set=False)

    with pytest.raises(_ChildStarted):
        dg001d_r4_script._orchestrate(arguments)

    _assert_no_credentials_on_disk(tmp_path)


def test_child_process_evidence_is_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    environment = _credential_environment()
    now = datetime.now(UTC)
    child = dg001d_r4_support.SupervisorProcessEvidence(
        pid=None,
        exit_code=1,
        stdout=f"using {environment['INTERGRAX_MONGODB_URI']}",
        stderr=f"key={_CHILD_API_KEY}",
        started_at=now,
        finished_at=now,
    )
    monkeypatch.setattr(dg001d_r4_script, "spawn_supervisor_child", lambda _environment: child)

    dg001d_r4_script._supervisor_main(SimpleNamespace(evidence_dir=tmp_path), environment)

    _assert_no_credentials_on_disk(tmp_path)
