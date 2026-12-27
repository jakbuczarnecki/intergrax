# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from intergrax.integrations.providers.relational_store.sqlite.config import ENV_SQLITE_DATA_DIR
from intergrax.integrations.providers.relational_store.sqlite.paths import (
    ENV_HUMAN_DECISIONS_DB,
    HUMAN_DECISIONS_DB_NAME,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
    reference_host_platform_persistence_kwargs,
)

from dispute_sim_application.host.factory import create_dispute_sim_backend_app
from dispute_sim_application.tests.dispute_sim_ac3_projection import (
    build_dispute_sim_host_test_manifest,
    build_dispute_sim_test_contract_authority,
    build_dispute_sim_test_registry_projection,
)
from dispute_sim_application.tests.host.conftest import DISPUTE_SIM_TEST_API_KEY, DISPUTE_SIM_TEST_TENANT_ID

pytestmark = [pytest.mark.unit]

_PREFIX = "/v1/dispute_sim"


@pytest.fixture
def _stub_host_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    install_host_llm_stub(monkeypatch)


@pytest.fixture
def _diagnostic_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    install_diagnostic_cursor_secret(monkeypatch)


@pytest.fixture
def dispute_sim_host_test_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "dispute_sim_application.host.factory.build_dispute_sim_manifest",
        lambda: build_dispute_sim_host_test_manifest(strict_platform_backing=True),
    )


def test_dispute_sim_backend_health(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    dispute_sim_host_test_manifest: None,
):
    client = TestClient(
        create_dispute_sim_backend_app(
            registry_projection=build_dispute_sim_test_registry_projection(),
            agent_contract_authority=build_dispute_sim_test_contract_authority(),
            runtime_events_db_path=runtime_events_db_path,
            execution_continuation_state_store=execution_continuation_state_store,
            **reference_host_platform_persistence_kwargs(),
        )
    )
    response = client.get("/health")
    assert response.status_code == 200


def test_dispute_sim_backend_lists_agents(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    dispute_sim_host_test_manifest: None,
):
    client = TestClient(
        create_dispute_sim_backend_app(
            registry_projection=build_dispute_sim_test_registry_projection(),
            agent_contract_authority=build_dispute_sim_test_contract_authority(),
            runtime_events_db_path=runtime_events_db_path,
            execution_continuation_state_store=execution_continuation_state_store,
            **reference_host_platform_persistence_kwargs(),
        )
    )
    response = client.get(f"{_PREFIX}/agents")
    assert response.status_code == 200
    assert "agents" in response.json()


def test_dispute_sim_backend_run(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    dispute_sim_host_test_manifest: None,
):
    client = TestClient(
        create_dispute_sim_backend_app(
            registry_projection=build_dispute_sim_test_registry_projection(),
            agent_contract_authority=build_dispute_sim_test_contract_authority(),
            runtime_events_db_path=runtime_events_db_path,
            execution_continuation_state_store=execution_continuation_state_store,
            **reference_host_platform_persistence_kwargs(),
        ),
        headers={"X-API-Key": DISPUTE_SIM_TEST_API_KEY},
    )
    response = client.post(
        f"{_PREFIX}/run",
        json={"tenant_id": DISPUTE_SIM_TEST_TENANT_ID, "message": "hello", "capability": "dispute.intake"},
    )
    assert response.status_code == 200, response.text
    assert response.json().get("state") == "completed"


class _HostRuntimeRequested(RuntimeError):
    """Abort the host factory at the runtime boundary, after recording what it hands over."""


def test_dispute_sim_host_hands_runtime_durable_human_decision_store(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    dispute_sim_host_test_manifest: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AFS-W7-05-P192: strict manifest, durable root under tmp_path."""
    monkeypatch.setenv(ENV_SQLITE_DATA_DIR, str(tmp_path))
    monkeypatch.delenv(ENV_HUMAN_DECISIONS_DB, raising=False)
    captured: dict[str, object] = {}

    def _record(*_args: object, **kwargs: object) -> None:
        captured.update(kwargs)
        raise _HostRuntimeRequested()

    with patch(
        "dispute_sim_application.host.factory.build_harness_host_runtime",
        side_effect=_record,
    ):
        with pytest.raises(_HostRuntimeRequested):
            create_dispute_sim_backend_app(
                registry_projection=build_dispute_sim_test_registry_projection(),
                agent_contract_authority=build_dispute_sim_test_contract_authority(),
                runtime_events_db_path=runtime_events_db_path,
                execution_continuation_state_store=execution_continuation_state_store,
                **reference_host_platform_persistence_kwargs(),
            )

    assert "disable_human_decision_persistence" not in captured
    assert isinstance(captured.get("human_decision_store"), SQLiteHumanDecisionStore)
    assert (tmp_path / HUMAN_DECISIONS_DB_NAME).is_file()


def test_dispute_sim_backend_refuses_a_run_of_another_tenant(
    runtime_events_db_path: Path,
    execution_continuation_state_store: ExecutionContinuationStateStore,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    dispute_sim_host_test_manifest: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One host serves one tenant: a key of another tenant cannot run on it."""
    monkeypatch.setenv(
        "DISPUTE_SIM_BACKEND_API_KEYS_JSON",
        json.dumps({"foreign-key": {"tenant_id": "tenant-foreign", "user_id": "user-1"}}),
    )
    client = TestClient(
        create_dispute_sim_backend_app(
            registry_projection=build_dispute_sim_test_registry_projection(),
            agent_contract_authority=build_dispute_sim_test_contract_authority(),
            runtime_events_db_path=runtime_events_db_path,
            execution_continuation_state_store=execution_continuation_state_store,
            **reference_host_platform_persistence_kwargs(),
        ),
        headers={"X-API-Key": "foreign-key"},
    )

    response = client.post(
        f"{_PREFIX}/run",
        json={"tenant_id": "tenant-foreign", "message": "hello", "capability": "dispute.intake"},
    )

    assert (response.status_code, response.json()) == (403, {"detail": "host_tenant_mismatch"})
