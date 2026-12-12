# © Artur Czarnecki. All rights reserved.

"""Test environment of the sanctioned GCA strict serving composition (no network export)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from intergrax.applications._shared import product_manifest_registry
from intergrax.applications._shared.strict_production_serving_launcher import (
    StrictProductionServingSession,
)
from intergrax.contracts.observability_export import (
    OtlpExportConfiguration,
    OtlpTransportPort,
)
from intergrax.runtime.observability.exporters.otlp import otlp_transport
from intergrax.runtime.observability.exporters.otlp.otlp_configuration import (
    validate_otlp_export_configuration,
)
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
)
from tests.qualification.prod_q._prod_q_strict_external_work_provider_qualification_config import (
    strict_post_run_governance_settings_fields,
    with_qualified_strict_external_work_provider_pin,
)
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import (
    with_strict_http_api_keys,
)

from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.manifest import APPLICATION_MANIFEST

_LOCAL_DUMMY_OTLP_ENDPOINT = "http://127.0.0.1:4318/v1/logs"


class _RecordingOtlpTransport:
    def __init__(self, config: OtlpExportConfiguration) -> None:
        validate_otlp_export_configuration(config)
        self.config = config

    def export(self, payload: object) -> None:
        del payload

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


def close_strict_serving_session(session: StrictProductionServingSession) -> None:
    if not session.lifecycle._process_closed:
        session.close()


def install_strict_serving_test_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    otlp_endpoint: str | None = None,
) -> None:
    """``otlp_endpoint`` names a real receiver: the real transport is then left in place."""
    sandbox_root = tmp_path / "gca-sandbox"
    sandbox_root.mkdir()
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))
    install_host_llm_stub(monkeypatch)
    install_diagnostic_cursor_secret(monkeypatch)
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "synthetic-qualification-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")
    monkeypatch.setenv(
        "GOVERNED_CONTRACTOR_OBSERVABILITY_OTLP_ENDPOINT",
        otlp_endpoint or _LOCAL_DUMMY_OTLP_ENDPOINT,
    )

    def _recording_transport(config: OtlpExportConfiguration) -> OtlpTransportPort:
        return _RecordingOtlpTransport(config)

    if otlp_endpoint is None:
        monkeypatch.setattr(otlp_transport, "OtlpTransport", _recording_transport)
    # Register the target with the import-policy authority, on an isolated copy of the catalog.
    monkeypatch.setattr(
        product_manifest_registry,
        "_REGISTERED",
        dict(product_manifest_registry.iter_product_manifests()),
    )
    product_manifest_registry.register_product_manifest(
        APPLICATION_MANIFEST.app_id,
        APPLICATION_MANIFEST,
    )


def strict_serving_settings(
    tmp_path: Path,
    *,
    execution_tenant_id: str,
    runtime_policy_bundle: object,
) -> GovernedContractorBackendSettings:
    return with_qualified_strict_external_work_provider_pin(
        with_strict_http_api_keys(
            replace(
                GovernedContractorBackendSettings.from_env(),
                include_mcp=False,
                include_scheduler=False,
                include_interaction_routes=False,
                include_task_control=False,
                runtime_policy_bundle=runtime_policy_bundle,  # type: ignore[arg-type]
                **strict_post_run_governance_settings_fields(tmp_path),
            ),
            execution_tenant_id=execution_tenant_id,
        ),
    )
