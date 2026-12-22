# © Artur Czarnecki. All rights reserved.

"""J-1 — research_application entry converges on UnifiedTaskRunner."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared.package_wiring import package_gate_memory_admission_evidence
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_process_composition import (
    create_reference_production_process_composition,
)
from intergrax.contracts.execution_identity import mint_run_id
from intergrax.runtime.nexus.nexus_loop import NexusLoop
from intergrax.runtime.task.task import Task, TaskResult, TaskState
from intergrax.runtime.task.task_result_authoritative_exposure_defaults import (
    terminal_task_result_exposure_no_decision_gate,
)
from testing_support.host_fixture_wiring import install_recording_otlp_transport
from testing_support.research_llm_test_support import configured_research_llm  # noqa: F401
from tests.unit.applications.test_reference_production_lifecycle_launcher import (
    _deploy_launcher,
    _governed_launcher,
)

from research_application.host.main import create_research_process_app
from research_application.host.reference_lifecycle_input import build_research_reference_lifecycle_input
from research_application.host.settings import ResearchBackendSettings

pytestmark = [pytest.mark.integration, pytest.mark.gate]


@pytest.fixture
def research_client(
    configured_research_llm: None,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    harness_auth_headers: dict[str, str],
    product_harness_api_key: str,
) -> Iterator[TestClient]:
    monkeypatch.setenv("RESEARCH_HOST_TENANT_ID", "t1")
    monkeypatch.setenv("INTERGRAX_HARNESS_TENANT_ID", "t1")
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "synthetic-j1-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
    monkeypatch.setenv("RESEARCH_VECTOR_STORE", "qdrant")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path / "sandbox"))
    monkeypatch.setenv("RESEARCH_OBSERVABILITY_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    monkeypatch.setenv("RESEARCH_RUNTIME_EVENTS_DB_PATH", str(tmp_path / "events.db"))
    # The strict host exports over OTLP; a recording transport stands in for the collector.
    install_recording_otlp_transport(monkeypatch)
    state_store = open_production_execution_continuation_state_store(
        tmp_path / "continuation.state",
        missing_file_policy="empty",
    )
    settings = ResearchBackendSettings.from_env()
    composition = create_reference_production_process_composition(
        execution_continuation_state_store=state_store,
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    # The reference launcher refuses NOT_COMPOSED trust admission; this test does not check trust verdicts.
    composition = dataclasses.replace(
        composition,
        agent_capability_runtime=SimpleNamespace(
            admin_service=SimpleNamespace(assert_revision_trust_admissible=lambda _revision: None),
        ),
    )
    projection_input, activation_request = build_research_reference_lifecycle_input(
        settings,
        runtime_revision_id="rev-j1",
        memory_admission_evidence=package_gate_memory_admission_evidence(),
    )
    launcher, governance = _governed_launcher(composition, settings=settings)
    _deploy_launcher(launcher, projection_input, activation_request, principal=governance.principal)
    with TestClient(
        create_research_process_app(process_composition=composition),
        headers=harness_auth_headers,
    ) as client:
        yield client
    state_store.close()


def test_research_settings_default_nexus_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RESEARCH_USE_NEXUS_LOOP", raising=False)
    monkeypatch.delenv("RESEARCH_USE_LEGACY_AGENT_ENGINE", raising=False)
    settings = ResearchBackendSettings.from_env()
    assert settings.use_nexus_loop is True


def test_research_run_uses_unified_task_runner(research_client: TestClient) -> None:
    """The HTTP entry converges on the host execution, which reaches the orchestration backend once."""

    async def _handle_task(task: Task, *_args: object, **_kwargs: object) -> TaskResult:
        assert task.tenant_id == "t1"
        assert task.context.capability == "research.pipeline"
        return TaskResult(
            task_id=task.task_id,
            run_id=mint_run_id(),
            state=TaskState.COMPLETED,
            answer="research summary",
            metadata={"graph_id": "g1", "agent_ids": ["research_a", "research_b"]},
            authoritative_decision_exposure=terminal_task_result_exposure_no_decision_gate(),
        )

    with patch.object(NexusLoop, "handle_task", new_callable=AsyncMock, side_effect=_handle_task) as run_mock:
        response = research_client.post(
            "/v1/research/run",
            json={
                "tenant_id": "t1",
                # The body may only assert the authenticated API-key service principal.
                "user_id": "harness-api-key",
                "session_id": "s1",
                "message": "compare vendors",
            },
        )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["answer"] == "research summary"
    assert payload["graph_id"] == "g1"
    assert payload["agent_ids"] == ["research_a", "research_b"]
    run_mock.assert_awaited_once()
