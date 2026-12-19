# © Artur Czarnecki. All rights reserved.

"""EC-06 smoke: authenticated strict HTTP runs pass through post-run governance (T-IGX-220-A)."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from pathlib import Path

import pytest
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.runtime.governance.post_run_governance_binding import PostRunGovernanceBinding
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig
from intergrax.runtime.replay.sqlite_replay_store import SQLiteRunRecordStore
from opentelemetry.exporter.otlp.proto.grpc import _log_exporter as grpc_log_exporter
from opentelemetry.exporter.otlp.proto.http import _log_exporter as http_log_exporter
from opentelemetry.sdk._logs.export import LogRecordExportResult
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as identity_support
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import strict_http_auth_headers
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    assert_no_leaked_owned_strict_http_invocation_sessions,
    build_strict_http_invocation_qual_fixture,
    close_registered_owned_strict_http_invocation_sessions,
    run_request_json,
    strict_http_qualification_asgi_lifespan,
)

pytestmark = pytest.mark.integration

_AGENT_ID = "external_contractor_adapter"


@pytest.fixture(autouse=True)
def _close_owned_sessions() -> Generator[None, None, None]:
    assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    close_registered_owned_strict_http_invocation_sessions()


def _recorded_run_ids(db_path: Path) -> list[str]:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute("SELECT run_id FROM replay_run_records ORDER BY rowid").fetchall()
    finally:
        conn.close()
    return [str(row[0]) for row in rows]


def test_three_consecutive_authenticated_strict_runs_are_recorded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fx = build_strict_http_invocation_qual_fixture(
        monkeypatch, tmp_path, revision_id="rev-ec06-allow", default_agent_id=_AGENT_ID
    )
    # No collector exists in the test environment: accept the OTLP export, keep delivery real.
    for module in (grpc_log_exporter, http_log_exporter):
        monkeypatch.setattr(module.OTLPLogExporter, "export", lambda *_: LogRecordExportResult.SUCCESS)
    assert fx.session.environment is not None
    bodies = []
    with strict_http_qualification_asgi_lifespan(fx) as client:
        for index in range(3):
            response = client.post(
                fx.run_url,
                json=run_request_json(fx.tenant_id, idempotency_key=f"idem-ec06-allow-{index}"),
                headers=strict_http_auth_headers(),
            )
            assert response.status_code == 200, response.text
            bodies.append(response.json())

    store = SQLiteRunRecordStore(str(tmp_path / "post-run-records.db"), tenant_id=fx.tenant_id)
    run_ids = _recorded_run_ids(tmp_path / "post-run-records.db")
    assert len(set(run_ids)) == 3, bodies
    for body, run_id in zip(bodies, run_ids, strict=True):
        assert body["run_id"] == run_id, body
        assert body["state"] == "completed", body
        assert body["answer"].strip(), body
        assert store.get(fx.tenant_id, run_id).status == "completed"


@pytest.mark.parametrize(("max_steps", "state"), [(0, "failed"), (1000, "completed")])
def test_max_steps_rule_blocks_authenticated_strict_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    max_steps: int,
    state: str,
) -> None:
    base_fields = identity_support.strict_post_run_governance_settings_fields
    config = ExecutionPolicyConfig(max_steps=max_steps, block_on_breach=True)
    monkeypatch.setattr(
        identity_support,
        "strict_post_run_governance_settings_fields",
        lambda root: {**base_fields(root), "post_run_replay_policy_config": config},
    )
    fx = identity_support.build_strict_http_invocation_qual_fixture(
        monkeypatch, tmp_path, revision_id="rev-ec06-steps", default_agent_id=_AGENT_ID
    )
    for module in (grpc_log_exporter, http_log_exporter):
        monkeypatch.setattr(module.OTLPLogExporter, "export", lambda *_: LogRecordExportResult.SUCCESS)
    verdicts: list[str | None] = []
    judge = PostRunGovernanceBinding.failure_reason

    def _observe(self: PostRunGovernanceBinding, **kwargs: object) -> str | None:
        verdicts.append(judge(self, **kwargs))
        return verdicts[-1]

    monkeypatch.setattr(PostRunGovernanceBinding, "failure_reason", _observe)
    with strict_http_qualification_asgi_lifespan(fx) as client:
        response = client.post(
            fx.run_url,
            json=run_request_json(fx.tenant_id, idempotency_key="idem-ec06-steps"),
            headers=strict_http_auth_headers(),
        )

        # Posture witness: the verdicts below are those of a STRICT host, not a lax one.
        posture = fx.app.state.harness_runtime.environment
        assert posture.execution_mode is ExecutionMode.STRICT
        assert wiring_fails_closed(posture) is True

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["state"] == state, body
    # ALLOW (max_steps=1000) completes; BLOCK (max_steps=0, block_on_breach) fails the run.
    assert (state == "completed") is (max_steps == 1000)
    if state == "failed":
        assert body["answer"] == "", body
        assert verdicts == ["post-run governance: blocked: ['Too many steps']"], verdicts
    else:
        assert body["answer"].strip(), body
        assert verdicts == [None], verdicts
