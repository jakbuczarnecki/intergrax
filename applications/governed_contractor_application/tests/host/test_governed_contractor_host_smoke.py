# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
)
from tests.qualification.prod_q._prod_q_strict_external_work_provider_qualification_config import (
    with_qualified_strict_external_work_provider_pin,
)
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import (
    _QUAL_USER,
    strict_http_auth_headers,
    with_strict_http_api_keys,
)
from tests.qualification.prod_q._prod_q_strict_http_invocation_identity_support import (
    strict_post_run_governance_settings_fields,
)
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)

from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)

pytestmark = [pytest.mark.unit]

_PREFIX = "/v1/governed_contractor"


@pytest.fixture
def _stub_host_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    install_host_llm_stub(monkeypatch)


@pytest.fixture
def _diagnostic_cursor_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    install_diagnostic_cursor_secret(monkeypatch)


@pytest.fixture
def _otlp_collector_transport(monkeypatch: pytest.MonkeyPatch):
    """Stub only external OTLP transport; SDK adapter compatibility is separate evidence."""
    from intergrax.contracts.observability_export import (
        OtlpExportConfiguration,
        OtlpTransportPort,
    )
    from intergrax.runtime.observability.exporters.otlp import otlp_transport
    from intergrax.runtime.observability.exporters.otlp.otlp_configuration import (
        validate_otlp_export_configuration,
    )
    from tests.qualification.ebh_5.test_ebh_5_behavioral_proofs import (
        _Ebh5RecordingOtlpTransport,
    )

    transport = _Ebh5RecordingOtlpTransport()

    def _recording_transport(config: OtlpExportConfiguration) -> OtlpTransportPort:
        validate_otlp_export_configuration(config)
        return transport

    monkeypatch.setattr(otlp_transport, "OtlpTransport", _recording_transport)
    return transport


@pytest.fixture(autouse=True)
def _gca_smoke_otlp_qualification_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from intergrax.applications._shared.package_wiring import (
        PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT,
    )
    from intergrax.contracts.sandbox_profile import SandboxProfile

    from governed_contractor_application.host.environment_profile import (
        build_governed_contractor_environment_profile,
    )

    sandbox_root = tmp_path / "gca-smoke-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)

    def _profile_with_qualification_otlp(settings):
        profile = build_governed_contractor_environment_profile(settings)
        sandbox = profile.sandbox or SandboxProfile()
        return profile.model_copy(
            update={
                "observability_profile": profile.observability_profile.model_copy(
                    update={
                        "otlp_export_endpoint": PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT,
                    },
                ),
                "sandbox": sandbox.model_copy(update={"root": sandbox_root}),
            },
        )

    monkeypatch.setattr(
        "governed_contractor_application.host.factory.build_governed_contractor_environment_profile",
        _profile_with_qualification_otlp,
    )


@pytest.fixture(autouse=True)
def _isolate_integration_catalogs():
    from tests.support.integration_catalog_isolation import reset_integration_tool_skill_catalogs

    reset_integration_tool_skill_catalogs()
    yield
    reset_integration_tool_skill_catalogs()


@pytest.fixture
def strict_gca_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _stub_host_llm: None,
    _diagnostic_cursor_secret: None,
    _otlp_collector_transport,
) -> Iterator[TestClient]:
    from intergrax.applications._shared import product_manifest_registry

    from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
        _test_policy_bundle,
    )
    from governed_contractor_application.manifest import APPLICATION_MANIFEST

    # Register the actual target through the existing import-policy authority.
    # Isolate the mutable product catalog so qualification cannot leak registration.
    monkeypatch.setattr(
        product_manifest_registry,
        "_REGISTERED",
        dict(product_manifest_registry.iter_product_manifests()),
    )
    product_manifest_registry.register_product_manifest(
        APPLICATION_MANIFEST.app_id,
        APPLICATION_MANIFEST,
    )
    # Same operational verifier posture as the existing strict P2C qualification.
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "eqo-p2c-synthetic-qualification-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")

    settings = with_qualified_strict_external_work_provider_pin(
        with_strict_http_api_keys(
            replace(
                GovernedContractorBackendSettings.from_env(),
                include_mcp=False,
                include_scheduler=False,
                include_interaction_routes=False,
                include_task_control=False,
                runtime_policy_bundle=_test_policy_bundle(),
                **strict_post_run_governance_settings_fields(tmp_path),
            ),
            execution_tenant_id=_GCA_ENV,
        ),
    )
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        assert session.readiness.ready_for_traffic
        handoff = session.serving_runtime_handoff
        assert handoff is not None
        assert handoff.identity.application_id == _gca_environment().application_id
        assert handoff.identity.application_environment_id == _GCA_ENV
        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
        )
        with TestClient(app, headers=strict_http_auth_headers()) as client:
            yield client
    finally:
        if not session.lifecycle._process_closed:
            session.close()


def test_governed_contractor_backend_health(
    strict_gca_client: TestClient,
):
    response = strict_gca_client.get("/health")
    assert response.status_code == 200


def test_governed_contractor_backend_lists_agents(
    strict_gca_client: TestClient,
):
    response = strict_gca_client.get(f"{_PREFIX}/agents")
    assert response.status_code == 200
    agents = response.json()["agents"]
    assert [agent["agent_id"] for agent in agents] == ["external_contractor_adapter"]
    assert "external_contractor.adapt" in agents[0]["capabilities"]


def test_governed_contractor_backend_run(
    strict_gca_client: TestClient,
    _otlp_collector_transport,
):
    response = strict_gca_client.post(
        f"{_PREFIX}/run",
        json={
            "tenant_id": _GCA_ENV,
            "user_id": _QUAL_USER,
            "message": "hello",
            "capability": "external_contractor.adapt",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json().get("state") == "completed"
    assert _otlp_collector_transport.received
