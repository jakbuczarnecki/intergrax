# © Artur Czarnecki. All rights reserved.

"""AdaptiveProfile.business_outcome_webhook changes what a composed host serves (AFS-W2-09 NT-13)."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.business_outcome_webhook_route import BUSINESS_OUTCOME_WEBHOOK_PATH
from intergrax.applications._shared.task_control_wiring import wire_harness_task_control
from intergrax.applications.contracts.business_outcome_webhook import BusinessOutcomeWebhookConfig
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.http_auth.harness_auth import HarnessAuthState
from intergrax.runtime.adaptive.signal_collector import SignalAssemblyInput, SignalCollector
from intergrax.runtime.adaptive.signal_store import SQLiteSignalStore

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_SECRET_ENV = "INTERGRAX_BUSINESS_OUTCOME_WEBHOOK_SECRET"
_SECRET = "nt13-webhook-signing-value"
_TENANT = "tenant-nt13"
_API_KEY = "nt13-harness-test-key"


def _env(db_path: Path, *, webhook: bool = True) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="t-nt13-webhook")
    weights = env.adaptive_profile.utility_weights.model_copy(update={"w_business": 0.5})
    env.adaptive_profile = env.adaptive_profile.model_copy(
        update={
            "enabled": True,
            "signal_store_path": db_path,
            "utility_weights": weights,
            "business_outcome_webhook": BusinessOutcomeWebhookConfig(enabled=True) if webhook else None,
        }
    )
    return env


def _client(env: ApplicationEnvironmentProfile, *, identity: bool = True) -> TestClient:
    app = FastAPI()
    if identity:
        app.state.harness_auth = HarnessAuthState(
            require_api_key=True, resolved_api_key=_API_KEY, api_key_principal_tenant_id=_TENANT
        )
    wire_harness_task_control(app, enabled=False, host_execution=object(), env=env)  # type: ignore[arg-type]
    return TestClient(app)


def _record_run(db_path: Path, *, tenant_id: str = _TENANT, run_id: str = "run-nt13") -> None:
    SignalCollector(SQLiteSignalStore(db_path=db_path)).record(
        SignalAssemblyInput(
            run_id=run_id, tenant_id=tenant_id, application_id="app", agent_id="agent", task_class="task"
        )
    )


def _post(
    client: TestClient,
    *,
    outcome: float = 0.8,
    secret: str = _SECRET,
    tenant_id: str = _TENANT,
    api_key: str | None = _API_KEY,
):
    body = json.dumps({"run_id": "run-nt13", "tenant_id": tenant_id, "business_outcome": outcome}).encode()
    timestamp = str(int(time.time()))
    digest = hmac.new(secret.encode(), f"{timestamp}:{body.decode()}".encode(), hashlib.sha256).hexdigest()
    config = BusinessOutcomeWebhookConfig()
    headers = {config.signature_header: f"sha256={digest}", config.timestamp_header: timestamp}
    if api_key is not None:
        headers["X-Api-Key"] = api_key
    return client.post(BUSINESS_OUTCOME_WEBHOOK_PATH, content=body, headers=headers)


def test_signed_outcome_reaches_the_stored_signal_and_its_utility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_SECRET_ENV, _SECRET)
    db_path = tmp_path / "signals.db"
    client = _client(_env(db_path))
    _record_run(db_path)
    store = SQLiteSignalStore(db_path=db_path)
    before = store.list_signals(tenant_id=_TENANT)[0]

    assert _post(client).status_code == 200

    after = store.list_signals(tenant_id=_TENANT)[0]
    assert after.business_outcome == 0.8
    assert after.utility is not None and before.utility is not None
    assert after.utility > before.utility
    assert _post(client).status_code == 200
    assert _post(client, outcome=-0.5).status_code == 409
    assert store.list_signals(tenant_id=_TENANT)[0].business_outcome == 0.8


def test_other_tenant_and_bad_signature_change_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SECRET_ENV, _SECRET)
    db_path = tmp_path / "signals.db"
    client = _client(_env(db_path))
    _record_run(db_path)

    _record_run(db_path, tenant_id="tenant-other")

    # A validly signed body naming another tenant is refused: the signature binds no tenant.
    assert _post(client, tenant_id="tenant-other").status_code == 400
    assert _post(client, secret="wrong").status_code == 401
    assert _post(client, api_key=None).status_code == 401
    assert _post(client, api_key="not-the-key").status_code == 401
    store = SQLiteSignalStore(db_path=db_path)
    for tenant_id in (_TENANT, "tenant-other"):
        assert store.list_signals(tenant_id=tenant_id)[0].business_outcome is None


def test_host_without_harness_identity_refuses_a_signed_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SECRET_ENV, _SECRET)
    db_path = tmp_path / "signals.db"
    client = _client(_env(db_path), identity=False)
    _record_run(db_path)

    assert _post(client).status_code == 401
    assert SQLiteSignalStore(db_path=db_path).list_signals(tenant_id=_TENANT)[0].business_outcome is None


def test_missing_signing_secret_refuses_every_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_SECRET_ENV, raising=False)
    db_path = tmp_path / "signals.db"
    client = _client(_env(db_path))
    _record_run(db_path)

    assert _post(client).status_code == 503
    assert SQLiteSignalStore(db_path=db_path).list_signals(tenant_id=_TENANT)[0].business_outcome is None


def test_profile_without_the_webhook_mounts_no_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_SECRET_ENV, _SECRET)

    assert _post(_client(_env(tmp_path / "signals.db", webhook=False))).status_code == 404
