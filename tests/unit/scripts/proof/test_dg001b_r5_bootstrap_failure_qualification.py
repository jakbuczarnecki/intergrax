# © Artur Czarnecki. All rights reserved.

"""Unit tests for DG-001B R5-R1 qualification helpers."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from intergrax.integrations.contracts.base import IntegrationStatus
from scripts.proof import dg001b_r5_bootstrap_failure_qualification as dg001b_r5_script
from scripts.proof import dg001b_r5_qualification_support as dg001b_r5_support
from scripts.proof.dg001b_r5_qualification_contracts import (
    ControlledFailingBackgroundWorkerConstructor,
    qualification_secret_sentinel,
)
from scripts.proof.dg001b_r5_qualification_support import (
    build_qualification_environment,
    evaluate_prerequisites,
    spawn_worker_child,
)

from local_workspace_application.host.environment_profile import (
    build_local_workspace_integration_profile,
)


def test_controlled_failing_constructor_raises_type_error_with_sentinel() -> None:
    constructor = ControlledFailingBackgroundWorkerConstructor()
    with pytest.raises(TypeError) as exc_info:
        constructor(
            kv_store=MagicMock(),
            execution_registry=MagicMock(),
            idempotency_store=None,
            causal_evidence_persistence=MagicMock(),
        )
    assert qualification_secret_sentinel() in str(exc_info.value)


def test_build_qualification_environment_sets_observability_without_fault_flag(
    tmp_path: Path,
) -> None:
    environment = build_qualification_environment(
        marker="dg001b-r5-r1-test",
        attempt_data_home=tmp_path,
        base_environment={},
    )
    assert "LOCAL_WORKSPACE_WORKER_CONSTRUCTION_FAULT" not in environment
    assert environment["LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_ENABLED"] == "true"
    assert environment["LOCAL_WORKSPACE_OBSERVABILITY_EXPORT_BACKEND"] == "elasticsearch"
    assert environment["LOCAL_WORKSPACE_DOCUMENT_STORE_BACKEND"] == "mongodb"
    assert environment["LOCAL_WORKSPACE_OBSERVABILITY_ENVIRONMENT"] == "dg001b-r5-r1-test"


def test_qualification_environment_uses_a_vector_store_the_strict_host_admits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    environment = build_qualification_environment(
        marker="dg001b-r5-r1-test",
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
        marker="dg001b-r5-r1-test",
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

    monkeypatch.setattr(dg001b_r5_support, "tcp_reachable", lambda host, port: True)
    monkeypatch.setattr(dg001b_r5_support, "http_reachable", only_qdrant_down)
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

    monkeypatch.setattr(dg001b_r5_script, "repository_root", lambda: tmp_path)
    monkeypatch.setattr(
        dg001b_r5_script,
        "resolve_proof_environment",
        lambda **_kwargs: SimpleNamespace(environment=dict(environment)),
    )
    monkeypatch.setattr(dg001b_r5_script, "evaluate_prerequisites", ready)
    monkeypatch.setattr(dg001b_r5_script, "spawn_worker_child", child)
    arguments = argparse.Namespace(attempt_id="preflight-url", ensure_redis=False, ensure_mongo_replica_set=False)
    with pytest.raises(_ChildStarted):
        dg001b_r5_script._orchestrate(arguments)
    assert probed == child_urls
    assert configured in ("", probed[0])


def test_qualification_environment_json_is_secret_free(tmp_path: Path) -> None:
    environment = build_qualification_environment(
        marker="dg001b-r5-r1-test",
        attempt_data_home=tmp_path,
        base_environment={},
    )
    serialized = json.dumps(environment)
    assert qualification_secret_sentinel() not in serialized


def test_spawn_worker_child_uses_qualification_child_script(tmp_path: Path) -> None:
    captured_command: list[str] = []

    def _runner(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        captured_command.extend(command)
        return subprocess.CompletedProcess(
            args=command,
            returncode=1,
            stdout="",
            stderr="TypeError: create_kafka_worker composition failure",
        )

    evidence = spawn_worker_child(
        build_qualification_environment(
            marker="dg001b-r5-r1-test",
            attempt_data_home=tmp_path,
            base_environment={},
        ),
        subprocess_runner=_runner,
    )
    assert captured_command
    assert captured_command[1].replace("\\", "/").endswith("scripts/proof/dg001b_r5_worker_child.py")
    assert evidence.exit_code == 1
