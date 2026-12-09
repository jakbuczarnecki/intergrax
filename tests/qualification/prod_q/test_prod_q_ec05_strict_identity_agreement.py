# © Artur Czarnecki. All rights reserved.

"""EC-05: tenant, principal, run id and policy-bundle revision agree through a strict GCA run."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from intergrax.contracts.governed_execution_result import GovernedExecutionResultV2
from intergrax.runtime.replay.sqlite_replay_store import ReplayStoreTenantMismatchError, SQLiteRunRecordStore
from opentelemetry.exporter.otlp.proto.grpc import _log_exporter as grpc_log_exporter
from opentelemetry.exporter.otlp.proto.http import _log_exporter as http_log_exporter
from opentelemetry.sdk._logs.export import LogRecordExportResult
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _close_owned_sessions() -> Generator[None, None, None]:
    support.assert_no_leaked_owned_strict_http_invocation_sessions()
    yield
    support.close_registered_owned_strict_http_invocation_sessions()


def test_strict_run_identity_agrees_and_mismatch_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fx = support.build_strict_http_invocation_qual_fixture(
        monkeypatch, tmp_path, revision_id="rev-ec05-identity", default_agent_id="external_contractor_adapter"
    )
    for module in (grpc_log_exporter, http_log_exporter):
        monkeypatch.setattr(module.OTLPLogExporter, "export", lambda *_: LogRecordExportResult.SUCCESS)
    bundle = support._qual_strict_http_policy_bundle()
    with support.strict_http_qualification_asgi_lifespan(fx) as client:
        prerequisite = support.post_strict_http_create_prerequisite(client, fx, idempotency_key="idem-ec05-identity")
        resources = fx.app.state.governed_external_work_host_session_resources
        host_runtime = fx.app.state.governed_contractor_host_runtime
        # One authorization boundary, one evaluator and the host's own stores (same instances).
        production = resources.production_runtime
        assert host_runtime.meaningful_side_effect_authorization_boundary is production.authorization_boundary
        assert host_runtime.runtime_policy_evaluator is production.policy_evaluator
        assert production.adapter.authorization_boundary is production.authorization_boundary
        assert production.orchestrator._execution_store is resources.host_stores.execution_store
        assert production.orchestrator._receipt_store is resources.host_stores.receipt_store
        assert production.orchestrator._bundle_store is resources.host_stores.bundle_store
        assert production.orchestrator._continuation_store is resources.host_stores.continuation_store

        result = resources.host_stores.execution_store.get_result(prerequisite.execution_id)
        assert isinstance(result, GovernedExecutionResultV2)
        assert result.tenant_id == fx.tenant_id
        assert result.principal_id == support._QUAL_PRINCIPAL
        assert str(result.run_id) == prerequisite.create_run_id
        decision = result.evaluated_policy_decision
        assert decision.bundle_id == bundle.bundle_id
        assert decision.bundle_version == bundle.version
        assert decision.bundle_digest == bundle.canonical_digest

        port = resources.operation_port
        assert (
            port._resolve_prior_create_result(
                prerequisite.execution_id, tenant_id=fx.tenant_id, principal_id=support._QUAL_PRINCIPAL
            )
            is not None
        )
        # Mismatched tenant or principal resolves nothing: the follow-on fails closed.
        assert (
            port._resolve_prior_create_result(
                prerequisite.execution_id, tenant_id=f"{fx.tenant_id}-other", principal_id=support._QUAL_PRINCIPAL
            )
            is None
        )
        assert (
            port._resolve_prior_create_result(
                prerequisite.execution_id, tenant_id=fx.tenant_id, principal_id="other-principal"
            )
            is None
        )

    records = SQLiteRunRecordStore(str(tmp_path / "post-run-records.db"), tenant_id=fx.tenant_id)
    assert records.get(fx.tenant_id, prerequisite.create_run_id).status == "completed"
    with pytest.raises(ReplayStoreTenantMismatchError, match="tenant does not match"):
        records.get(f"{fx.tenant_id}-other", prerequisite.create_run_id)
