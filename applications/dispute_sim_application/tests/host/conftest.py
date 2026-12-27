# © Artur Czarnecki. All rights reserved.

"""Explicit STRICT deployment inputs for Dispute Sim host tests (tenant, OTLP endpoint, sandbox root)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.contracts.execution_continuation_state_store import ExecutionContinuationStateStore
from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
from opentelemetry.sdk._logs.export import LogRecordExportResult

DISPUTE_SIM_TEST_TENANT_ID = "dispute-sim-test-tenant"
DISPUTE_SIM_TEST_OTLP_ENDPOINT = "http://127.0.0.1:4318/v1/logs"
DISPUTE_SIM_TEST_API_KEY = "dispute-sim-test-key"


@pytest.fixture(autouse=True)
def _dispute_sim_strict_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("INTERGRAX_INTEGRATION_NOTIFICATION_CHANNEL", "log")
    monkeypatch.setenv("INTERGRAX_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "synthetic-test-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
    monkeypatch.setenv("INTERGRAX_QDRANT_TENANT_ID", "dispute-sim-test-tenant")
    # The STRICT host takes identity from the request context only: tests name one API key identity.
    monkeypatch.setenv(
        "DISPUTE_SIM_BACKEND_API_KEYS_JSON",
        json.dumps({DISPUTE_SIM_TEST_API_KEY: {"tenant_id": DISPUTE_SIM_TEST_TENANT_ID, "user_id": "user-1"}}),
    )
    monkeypatch.setenv("DISPUTE_SIM_HOST_TENANT_ID", DISPUTE_SIM_TEST_TENANT_ID)
    monkeypatch.setenv("DISPUTE_SIM_OBSERVABILITY_OTLP_ENDPOINT", DISPUTE_SIM_TEST_OTLP_ENDPOINT)
    sandbox_root = tmp_path / "dispute-sim-sandbox"
    sandbox_root.mkdir()
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))


@pytest.fixture
def runtime_events_db_path(tmp_path: Path) -> Path:
    """STRICT runtime event persistence needs an explicit deployment path; tests name one."""
    return tmp_path / "runtime-events.db"


@pytest.fixture
def execution_continuation_state_store(tmp_path: Path) -> ExecutionContinuationStateStore:
    """STRICT hosts bind an explicit durable continuation store; tests open one under tmp_path."""
    return open_production_execution_continuation_state_store(
        tmp_path / "continuation-state.json",
        missing_file_policy="empty",
    )


@pytest.fixture(autouse=True)
def _accepting_otlp_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    """Critical events fail execution when export fails, and unit tests have no collector."""
    monkeypatch.setattr(OTLPLogExporter, "export", lambda _self, _batch: LogRecordExportResult.SUCCESS)
