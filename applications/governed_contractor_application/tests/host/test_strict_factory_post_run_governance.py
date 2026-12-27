# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Strict GCA factory wires post-run governance into the host loop (T-IGX-184-A)."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.applications._shared.harness_host_orchestration_topology_wiring import (
    HarnessHostOrchestrationTopologyReliabilityCompositionError,
)
from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime
from intergrax.fastapi_core.auth.api_key import ApiKeyIdentity
from starlette.testclient import TestClient
from tests.qualification.prod_q import _prod_q_strict_http_invocation_identity_support as support

from governed_contractor_application.host import factory
from governed_contractor_application.host.factory import _host_run_tenant
from governed_contractor_application.host.settings import GovernedContractorBackendSettings

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize(
    "missing",
    [
        "post_run_governance_trace_db_path",
        "post_run_governance_run_record_db_path",
        "post_run_governance_metrics_db_path",
        "post_run_replay_policy_config",
        "post_run_history_policy_config",
    ],
)
def test_strict_factory_fails_closed_without_post_run_governance_input(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    missing: str,
) -> None:
    complete = support.strict_post_run_governance_settings_fields

    def _incomplete(root: Path) -> dict[str, object]:
        return {name: value for name, value in complete(root).items() if name != missing}

    monkeypatch.setattr(support, "strict_post_run_governance_settings_fields", _incomplete)
    # The strict ASGI factory closes the session itself when composition fails.
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)
    expected = missing.replace("post_run_governance_trace_db_path", "trace_db_path")
    with pytest.raises(HarnessHostOrchestrationTopologyReliabilityCompositionError, match=expected):
        support.build_strict_http_invocation_qual_fixture(
            monkeypatch,
            tmp_path,
            revision_id="rev-t184-missing-input",
        )


def test_strict_factory_hands_durable_post_run_binding_to_the_host_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[dict[str, object]] = []
    build = factory.build_harness_host_runtime

    def _capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs)
        return build(*args, **kwargs)

    monkeypatch.setattr(factory, "build_harness_host_runtime", _capture)
    # The ASGI lifespan below closes the session.
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)

    fixture = support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-t184-wired",
        default_agent_id="external_contractor_adapter",
    )
    # Running the ASGI lifespan once releases the host runtime's non-daemon threads.
    with TestClient(fixture.app):
        pass

    paths = support.strict_post_run_governance_settings_fields(tmp_path)
    serving = [call for call in captured if call["post_run_governance"] is not None]
    assert serving
    assert serving[-1]["trace_db_path"] == paths["post_run_governance_trace_db_path"]
    assert paths["post_run_governance_run_record_db_path"].is_file()


def test_strict_factory_shares_one_authorization_boundary_evaluator_and_stores(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[dict[str, object]] = []
    build = factory.build_harness_host_runtime

    def _capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs)
        return build(*args, **kwargs)

    monkeypatch.setattr(factory, "build_harness_host_runtime", _capture)
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)
    fixture = support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-ec05-shared",
        default_agent_id="external_contractor_adapter",
    )
    with TestClient(fixture.app):
        resources = fixture.app.state.governed_external_work_host_session_resources
        host_runtime = fixture.app.state.governed_contractor_host_runtime
        production = resources.production_runtime
        assert host_runtime.meaningful_side_effect_authorization_boundary is production.authorization_boundary
        assert host_runtime.runtime_policy_evaluator is production.policy_evaluator
        serving = [call for call in captured if call["post_run_governance"] is not None]
        assert serving[-1]["runtime_policy_evaluator"] is production.policy_evaluator
        assert resources.host_stores is fixture.session.composition.governed_external_work_host_store_bundle
        stores = resources.host_stores
        assert production.orchestrator._execution_store is stores.execution_store
        assert production.orchestrator._receipt_store is stores.receipt_store
        assert production.orchestrator._bundle_store is stores.bundle_store
        assert production.orchestrator._continuation_store is stores.continuation_store


def test_strict_factory_gates_tools_and_execution_on_the_bound_run_tenant(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Strict runs execute under the environment tenant, not ``app_id``: that is what is gated."""
    captured: list[dict[str, object]] = []
    runtimes: list[HarnessHostRuntime] = []
    build = factory.build_harness_host_runtime

    def _capture(*args: object, **kwargs: object) -> object:
        captured.append(kwargs)
        runtimes.append(build(*args, **kwargs))
        return runtimes[-1]

    monkeypatch.setattr(factory, "build_harness_host_runtime", _capture)
    monkeypatch.setattr(support, "register_owned_strict_http_invocation_session", lambda session: session)
    fixture = support.build_strict_http_invocation_qual_fixture(
        monkeypatch,
        tmp_path,
        revision_id="rev-w7-05-run-tenant",
        default_agent_id="external_contractor_adapter",
    )
    with TestClient(fixture.app):
        wiring_tenant = runtimes[-1].env_wiring.tool_wiring.wiring_context.tenant_id

    binding = captured[-1]["strict_production_serving_execution_tenant_binding"]
    assert wiring_tenant == binding.authoritative_execution_tenant_id
    assert wiring_tenant != captured[-1]["tenant_id"]
    assert captured[-1]["gate_execution_tenant"] is True


@pytest.mark.parametrize(
    "tenants,production_mode,expected",
    [(("tenant-a", "tenant-a"), True, "tenant-a"), (("tenant-a",), False, "tenant-a"), ((), False, None)],
)
def test_host_run_tenant_without_a_strict_binding(
    tenants: tuple[str, ...], production_mode: bool, expected: str | None
) -> None:
    keys = {f"key-{i}": ApiKeyIdentity(tenant_id=t, user_id="u", scopes=("*",)) for i, t in enumerate(tenants)}
    settings = GovernedContractorBackendSettings(api_keys_map=keys)

    assert _host_run_tenant(None, settings, production_mode=production_mode) == expected


@pytest.mark.parametrize("tenants,production_mode", [(("tenant-a", "tenant-b"), False), ((), True)])
def test_host_without_one_run_tenant_fails_closed(tenants: tuple[str, ...], production_mode: bool) -> None:
    keys = {f"key-{i}": ApiKeyIdentity(tenant_id=t, user_id="u", scopes=("*",)) for i, t in enumerate(tenants)}
    settings = GovernedContractorBackendSettings(api_keys_map=keys)

    with pytest.raises(HarnessHostOrchestrationTopologyReliabilityCompositionError):
        _host_run_tenant(None, settings, production_mode=production_mode)
