# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""Shipped Legal host serves one tenant; a key cannot act on `/runs` for another tenant."""

from __future__ import annotations

import secrets
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.fastapi_core.auth.api_key import ApiKeyIdentity
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.rag.embedding.engine.embedding_engine import EmbeddingEngine
from intergrax.runtime.task.host_tenant_gate import TenantBoundHostTaskExecution
from intergrax.runtime.task.task import Task, TaskContext
from intergrax.runtime.task.task_run_bridge import task_to_execution_payload
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
    install_recording_otlp_transport,
)

from legal_application.host.main import create_legal_process_app
from legal_application.host.settings import LegalBackendSettings
from legal_application.tests.legal_reference_lifecycle import activated_legal_composition


def _body(tenant: str, user: str) -> dict[str, object]:
    task = Task(
        tenant_id=tenant,
        user_id=user,
        session_id=f"session-{tenant}",
        agent_id="legal",
        message="hello",
        context=TaskContext(capability="legal.review"),
    )
    return {"payload": task_to_execution_payload(task)}


def test_runs_are_bound_to_the_authenticated_tenant(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    install_recording_otlp_transport(monkeypatch)
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "tenant-a")
    monkeypatch.setenv("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", secrets.token_urlsafe(48))
    settings = LegalBackendSettings(
        runtime_events_db_path=str(tmp_path / "events.db"),
        observability_otlp_endpoint="http://127.0.0.1:4317",
        host_tenant_id="tenant-a",
        environment=ApiEnvironment.DEV,
        legal_llm_provider="ollama",
        identity_source="context_only",
        api_keys_map={
            "key-a": ApiKeyIdentity(tenant_id="tenant-a", user_id="ua", scopes=("*",)),
            "key-b": ApiKeyIdentity(tenant_id="tenant-b", user_id="ub", scopes=("*",)),
        },
    )
    executed: list[tuple[str, str]] = []
    real_execute = TenantBoundHostTaskExecution.execute

    async def recording_execute(self, task, *args, **kwargs):
        executed.append((task.tenant_id, task.user_id))
        return await real_execute(self, task, *args, **kwargs)

    monkeypatch.setattr(TenantBoundHostTaskExecution, "execute", recording_execute)

    with activated_legal_composition(settings, tmp_path) as (composition, _):
        app = create_legal_process_app(process_composition=composition, settings=settings)

        def client(key: str) -> TestClient:
            return TestClient(app, headers={"Authorization": "Bearer gate-test-harness-key", "X-API-Key": key})

        own = client("key-a").post("/runs", json=_body("tenant-a", "ua"))
        assert own.status_code == 201
        run_id = own.json()["run_id"]
        read = client("key-a").get(f"/runs/{run_id}")
        assert read.json()["status"] == "completed"
        foreign = client("key-b").post("/runs", json=_body("tenant-b", "ub"))
        assert foreign.status_code == 403
        assert foreign.json() == {"detail": "host_tenant_mismatch"}
        assert executed == [("tenant-a", "ua")]

        assert client("key-b").post("/runs", json=_body("tenant-a", "ua")).status_code == 403
        assert client("key-a").post("/runs", json=_body("tenant-a", "other")).status_code == 403
        assert len(executed) == 1

        assert client("key-b").get(f"/runs/{run_id}").status_code == 404
        assert client("key-b").post(f"/runs/{run_id}/cancel").status_code == 404
        assert client("key-a").post(f"/runs/{run_id}/cancel").status_code == 409


def test_chat_with_an_api_key_runs_as_a_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    install_recording_otlp_transport(monkeypatch)
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "tenant-a")
    monkeypatch.setenv("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", secrets.token_urlsafe(48))
    settings = LegalBackendSettings(
        runtime_events_db_path=str(tmp_path / "events.db"),
        observability_otlp_endpoint="http://127.0.0.1:4317",
        host_tenant_id="tenant-a",
        environment=ApiEnvironment.DEV,
        legal_llm_provider="ollama",
        identity_source="body_or_context",
        api_keys_map={"key-a": ApiKeyIdentity(tenant_id="tenant-a", user_id="ua", scopes=("*",))},
    )
    # A verified caller gets memory recall, which embeds the query; no embedding server runs here.
    monkeypatch.setattr(
        EmbeddingEngine, "_embed_with_retry", lambda self, provider, texts: np.ones((len(texts), 16), dtype=np.float32)
    )
    executed: list[Task] = []
    real_execute = TenantBoundHostTaskExecution.execute

    async def recording_execute(self, task, *args, **kwargs):
        executed.append(task)
        return await real_execute(self, task, *args, **kwargs)

    monkeypatch.setattr(TenantBoundHostTaskExecution, "execute", recording_execute)

    with activated_legal_composition(settings, tmp_path) as (composition, _):
        app = create_legal_process_app(process_composition=composition, settings=settings)
        client = TestClient(app, headers={"Authorization": "Bearer gate-test-harness-key", "X-API-Key": "key-a"})
        body = {"message": "hello", "session_id": "s-chat"}

        foreign = client.post("/v1/legal/chat", json={**body, "tenant_id": "tenant-b"})
        own = client.post("/v1/legal/chat", json=body)

    assert foreign.status_code == 400
    assert own.status_code == 200, own.text
    [task] = executed
    assert (task.tenant_id, task.user_id) == ("tenant-a", "ua")
    assert task.canonical_identity is not None
    assert task.canonical_identity.principal_type is PrincipalType.SERVICE
