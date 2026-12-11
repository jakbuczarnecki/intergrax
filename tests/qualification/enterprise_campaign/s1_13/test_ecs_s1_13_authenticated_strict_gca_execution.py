# © Artur Czarnecki. All rights reserved.

"""ECS-S1-13: authenticated strict ``external_contractor.adapt`` through the GCA host.

Serving entry point: ``create_governed_contractor_strict_production_asgi_app`` over an opened
strict production serving session, driven in process through the ASGI lifespan. The product's
default decision requirement policy is used. Fakes stand only at external ports: the external
work provider, the LLM and the OTLP export.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Generator
from pathlib import Path

import pytest
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.contracts.execution_continuation import ExecutionContinuationError, ExecutionContinuationErrorCode
from intergrax.fastapi_core.protocol import ApiHeaders
from intergrax.runtime.governance.production_governance_composition import (
    BundleAttestedGovernanceEvaluation,
    BundleBoundGovernanceService,
)
from intergrax.runtime.replay.policy import PolicyDecisionType
from intergrax.runtime.replay.sqlite_replay_store import ReplayStoreTenantMismatchError, SQLiteRunRecordStore
from opentelemetry.exporter.otlp.proto.grpc import _log_exporter as grpc_log_exporter
from opentelemetry.exporter.otlp.proto.http import _log_exporter as http_log_exporter
from opentelemetry.sdk._logs.export import LogRecordExportResult
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support
from tests.qualification.prod_q._prod_q_r1_r7_q_p2_strict_integrated_e2e import load_d4_launcher_module
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import (
    _QUAL_USER,
    _WRONG_TENANT_KEY,
    strict_http_auth_headers,
)
from tests.qualification.prod_q.test_prod_q_r1_r7_q_p2_c_http_execution_admission import _physical_in_flight

pytestmark = pytest.mark.integration

_AGENT_ID = "external_contractor_adapter"
_RECORD_DB = "post-run-records.db"


@pytest.fixture(autouse=True)
def _close_owned_sessions() -> Generator[None, None, None]:
    support.assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    support.close_registered_owned_strict_http_invocation_sessions()


def _strict_host(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    revision_id: str,
) -> support.StrictHttpInvocationQualFixture:
    fx = support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id=revision_id,
        default_agent_id=_AGENT_ID,
        permissive_decision_policy=False,
    )
    # No collector exists in the test environment: accept the OTLP export, keep delivery real.
    for module in (grpc_log_exporter, http_log_exporter):
        monkeypatch.setattr(module.OTLPLogExporter, "export", lambda *_: LogRecordExportResult.SUCCESS)
    return fx


def _record_rows(tmp_path: Path) -> list[tuple[str, str, str]]:
    conn = sqlite3.connect(tmp_path / _RECORD_DB)
    try:
        rows = conn.execute("SELECT tenant_id, run_id, record_json FROM replay_run_records ORDER BY rowid").fetchall()
    finally:
        conn.close()
    return [(str(tenant), str(run_id), str(payload)) for tenant, run_id, payload in rows]


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_authenticated_strict_smoke(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    attempt: int,
) -> None:
    fx = _strict_host(monkeypatch, tmp_path, revision_id=f"rev-s1-13-smoke-{attempt}")
    bundle = support._qual_strict_http_policy_bundle()

    verdicts: list[tuple[str, str, str, BundleAttestedGovernanceEvaluation]] = []
    evaluate = BundleBoundGovernanceService.evaluate

    def _observe(self: BundleBoundGovernanceService, tenant_id: str, run_id: str, agent_id: str) -> object:
        evaluation = evaluate(self, tenant_id, run_id, agent_id)
        verdicts.append((tenant_id, run_id, agent_id, evaluation))
        return evaluation

    monkeypatch.setattr(BundleBoundGovernanceService, "evaluate", _observe)

    handoff = fx.session.serving_runtime_handoff
    assert handoff is not None and handoff.colocated_execution_admission is not None
    adapter = handoff.colocated_execution_admission.physical_gate.adapter
    unit_ref = handoff.identity.serving_unit_ref
    in_flight_at_provider_call: list[int] = []
    create_work = fx.external_work_fake.create_work

    def _create_work(request: object) -> object:
        in_flight_at_provider_call.append(_physical_in_flight(adapter, unit_ref))
        return create_work(request)

    monkeypatch.setattr(fx.external_work_fake, "create_work", _create_work)

    launcher, import_error = load_d4_launcher_module()
    assert import_error is None, import_error
    state_file = launcher._storage_and_adapter(tmp_path)[0].continuation_state_file
    with support.strict_http_qualification_asgi_lifespan(fx) as client:
        # Lease lifecycle: the serving host is the only writer of the continuation state.
        assert fx.session.composition.execution_continuation_state_store.is_durable is True
        with pytest.raises(ExecutionContinuationError) as second_writer:
            open_production_execution_continuation_state_store(state_file, missing_file_policy="empty")
        assert second_writer.value.code is ExecutionContinuationErrorCode.STORE_QUERY_FAILED, second_writer.value
        assert "writer" in str(second_writer.value), second_writer.value

        health = client.get("/health")
        assert health.status_code == 200, health.text

        listing = client.get(f"{fx.run_url.removesuffix('/run')}/agents", headers=strict_http_auth_headers())
        assert listing.status_code == 200, listing.text
        agents = {agent["agent_id"]: agent for agent in listing.json()["agents"]}
        assert _AGENT_ID in agents
        assert "external_contractor.adapt" in agents[_AGENT_ID]["capabilities"]

        # STRICT posture witness taken from the host that serves the run below.
        posture = fx.app.state.harness_runtime.environment
        assert posture.execution_mode is ExecutionMode.STRICT
        assert wiring_fails_closed(posture) is True

        created = support.post_strict_http_create_prerequisite(client, fx, idempotency_key=f"idem-s1-13-{attempt}")
        # Completed for the client: HTTP 200 alone also carries a withheld, failed result.
        assert created.create_response_body["state"] == "completed", created.create_response_body
        resources = fx.app.state.governed_external_work_host_session_resources
        result = resources.host_stores.execution_store.get_result(created.execution_id)
        assert result.tenant_id == fx.tenant_id
        assert result.principal_id == _QUAL_USER
        assert result.evaluated_policy_decision.bundle_id == bundle.bundle_id
        assert _physical_in_flight(adapter, unit_ref) == 0

    # Admission held the unit during the delegate and released it; the lifespan released the lease.
    assert in_flight_at_provider_call == [1]
    assert fx.session._closed is True
    open_production_execution_continuation_state_store(state_file, missing_file_policy="empty").close()

    ((tenant_id, run_id, payload),) = _record_rows(tmp_path)
    assert (tenant_id, run_id) == (fx.tenant_id, created.create_run_id)
    store = SQLiteRunRecordStore(str(tmp_path / _RECORD_DB), tenant_id=fx.tenant_id)
    record = store.get(fx.tenant_id, run_id)
    assert record.status == "completed"
    assert record.metadata == {
        "configured_thresholds": [],
        "policy_bundle_id": bundle.bundle_id,
        "policy_bundle_version": bundle.version,
        "policy_bundle_digest": bundle.canonical_digest,
    }, payload
    assert json.loads(payload)["metadata"] == record.metadata
    with pytest.raises(ReplayStoreTenantMismatchError):
        store.get(f"{fx.tenant_id}-other", run_id)

    ((verdict_tenant, verdict_run, verdict_agent, evaluation),) = verdicts
    assert (verdict_tenant, verdict_run, verdict_agent) == (fx.tenant_id, run_id, _AGENT_ID)
    assert evaluation.decision.decision is not PolicyDecisionType.BLOCK
    assert evaluation.policy_bundle.canonical_digest == bundle.canonical_digest


def test_unauthenticated_and_wrong_tenant_requests_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fx = _strict_host(monkeypatch, tmp_path, revision_id="rev-s1-13-refusal")
    agents_url = f"{fx.run_url.removesuffix('/run')}/agents"
    body = support.run_request_json(fx.tenant_id, idempotency_key="idem-s1-13-refused")
    wrong_tenant_body = support.run_request_json(
        f"{fx.tenant_id}-unauthorized-caller", idempotency_key="idem-s1-13-wrong-tenant"
    )

    with support.strict_http_qualification_asgi_lifespan(fx) as client:
        assert client.post(fx.run_url, json=body).status_code == 401
        assert client.post(fx.run_url, json=body, headers={ApiHeaders.API_KEY: "unknown-key"}).status_code == 401
        assert client.get(agents_url).status_code == 401
        # A valid credential of another tenant, then a valid caller naming another tenant.
        foreign = client.post(fx.run_url, json=wrong_tenant_body, headers=strict_http_auth_headers(_WRONG_TENANT_KEY))
        assert foreign.status_code == 403, foreign.text
        foreign_body = client.post(fx.run_url, json=body, headers=strict_http_auth_headers(_WRONG_TENANT_KEY))
        assert foreign_body.status_code == 403, foreign_body.text
        spoofed = client.post(fx.run_url, json=wrong_tenant_body, headers=strict_http_auth_headers())
        assert spoofed.status_code == 400, spoofed.text

    assert fx.external_work_fake.create_calls == 0
    assert _record_rows(tmp_path) == []
