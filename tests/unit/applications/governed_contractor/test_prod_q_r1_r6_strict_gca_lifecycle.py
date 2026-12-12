# © Artur Czarnecki. All rights reserved.

"""PROD-Q-R1-R6 — composition launcher owns continuation store open/close lifecycle."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_process_lifecycle import (
    ProductionProcessLifecycle,
)
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    resolve_dependency_concurrency_admission_configuration,
)
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationErrorCode,
    ExecutionContinuationIdentity,
    ExecutionContinuationLifecycleState,
    PendingExecutionContinuation,
)
from intergrax.contracts.execution_identity import mint_attempt_id, mint_execution_id
from intergrax.contracts.governed_continuation_correlation import ContinuationReason
from intergrax.contracts.sandbox_profile import SandboxProfile
from intergrax.runtime.execution.continuation.durability_policy import (
    validate_execution_continuation_for_composition,
)
from intergrax.runtime.execution.continuation.persistence import (
    InMemoryExecutionContinuationStateStore,
)
from starlette.testclient import TestClient
from testing_support.builder import canonical_run_id_for_tests, canonical_task_id_for_tests
from testing_support.host_fixture_wiring import (
    install_diagnostic_cursor_secret,
    install_host_llm_stub,
)
from tests.qualification.prod_q._prod_q_strict_external_work_provider_qualification_config import (
    strict_post_run_governance_settings_fields,
    with_qualified_strict_external_work_provider_pin,
)
from tests.qualification.prod_q._prod_q_strict_http_caller_auth import (
    strict_http_auth_headers,
    with_strict_http_api_keys,
)
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
    _storage_and_adapter,
)

from governed_contractor_application.host.main import create_governed_contractor_process_app
from governed_contractor_application.host.settings import GovernedContractorBackendSettings
from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)

pytestmark = [pytest.mark.unit]


@pytest.fixture(autouse=True)
def _r6_gca_product_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    from intergrax.applications._shared import product_manifest_registry
    from tests.support.integration_catalog_isolation import reset_integration_tool_skill_catalogs

    from governed_contractor_application.manifest import APPLICATION_MANIFEST

    reset_integration_tool_skill_catalogs()
    monkeypatch.setattr(
        product_manifest_registry,
        "_REGISTERED",
        dict(product_manifest_registry.iter_product_manifests()),
    )
    product_manifest_registry.register_product_manifest(
        APPLICATION_MANIFEST.app_id,
        APPLICATION_MANIFEST,
    )


@pytest.fixture(autouse=True)
def _r6_strict_inbound_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INTERGRAX_INBOUND_VERIFIER", "slack")
    monkeypatch.setenv("INTERGRAX_SLACK_SIGNING_SECRET", "eqo-p2c-synthetic-qualification-secret")
    monkeypatch.setenv("INTERGRAX_SLACK_VERIFY_SIGNATURE", "true")


@pytest.fixture(autouse=True)
def _r6_isolate_integration_catalogs() -> None:
    from tests.support.integration_catalog_isolation import reset_integration_tool_skill_catalogs

    reset_integration_tool_skill_catalogs()
    yield
    reset_integration_tool_skill_catalogs()


@pytest.fixture(autouse=True)
def _r6_qualification_otlp_transport(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from intergrax.applications._shared.package_wiring import (
        PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT,
    )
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

    recording = _Ebh5RecordingOtlpTransport()

    def _recording_factory(config: OtlpExportConfiguration) -> OtlpTransportPort:
        validate_otlp_export_configuration(config)
        return recording

    monkeypatch.setattr(otlp_transport, "OtlpTransport", _recording_factory)

    from governed_contractor_application.host import environment_profile as gca_env

    _original = gca_env.build_governed_contractor_environment_profile

    sandbox_root = tmp_path / "r6-qualification-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)

    def _profile_with_qualification_otlp(settings):
        profile = _original(settings)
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
        gca_env,
        "build_governed_contractor_environment_profile",
        _profile_with_qualification_otlp,
    )
    monkeypatch.setattr(
        "governed_contractor_application.host.factory.build_governed_contractor_environment_profile",
        _profile_with_qualification_otlp,
    )


def _qualification_governed_contractor_settings(
    tmp_path: Path,
    *,
    base: GovernedContractorBackendSettings | None = None,
) -> GovernedContractorBackendSettings:
    from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
        _test_policy_bundle,
    )

    settings = base or GovernedContractorBackendSettings.from_env()
    return with_qualified_strict_external_work_provider_pin(
        with_strict_http_api_keys(
            replace(
                settings,
                include_mcp=False,
                include_scheduler=False,
                include_interaction_routes=False,
                include_task_control=False,
                runtime_policy_bundle=_test_policy_bundle(),  # type: ignore[arg-type]
                **strict_post_run_governance_settings_fields(tmp_path),
            ),
            execution_tenant_id=_GCA_ENV,
        ),
    )


def _strict_serving_app(
    session,
    *,
    settings: GovernedContractorBackendSettings,
):
    return create_governed_contractor_strict_production_asgi_app(
        session,
        settings=settings,
        host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
    )


def test_launcher_owned_normal_startup_serve_and_shutdown_releases_writer_lease(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    install_host_llm_stub(monkeypatch)
    monkeypatch.setenv("INTERGRAX_RELATIONAL_DB", str(tmp_path / "relational.db"))
    sandbox_root = tmp_path / "r6-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))

    storage, _ = _storage_and_adapter(tmp_path)
    state_file = storage.continuation_state_file
    settings = _qualification_governed_contractor_settings(tmp_path)
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        store = session.composition.execution_continuation_state_store
        assert store.is_durable is True
        app = _strict_serving_app(session, settings=settings)
        harness = app.state.harness_runtime
        assert harness is not None
        runtime_env = harness.env_wiring.build_context.environment
        admission = resolve_dependency_concurrency_admission_configuration(
            runtime_env.reliability_profile.dependency_concurrency_admission,
            production_mode=runtime_env.execution_mode.value == "strict",
        )
        assert admission is not None
        pending = PendingExecutionContinuation(
            continuation_id="cont_r6_serve",
            identity=ExecutionContinuationIdentity(
                task_id=canonical_task_id_for_tests("r6-lifecycle"),
                run_id=canonical_run_id_for_tests("r6-lifecycle"),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            ),
            lifecycle_state=ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN,
            revision=1,
            reason=ContinuationReason.SECURITY,
            pause_id="pause",
            human_request_id="hr",
        )
        with TestClient(app, headers=strict_http_auth_headers()) as client:
            assert client.app is app
            assert store.begin_current_episode_if_predecessor_allows(pending)
        reopened = open_production_execution_continuation_state_store(
            state_file,
            missing_file_policy="empty",
        )
        reopened.close()
    finally:
        if not session.lifecycle._process_closed:
            session.close()


def test_launcher_owned_startup_failure_releases_writer_lease(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    sandbox_root = tmp_path / "r6-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))

    storage, _ = _storage_and_adapter(tmp_path)
    state_file = storage.continuation_state_file
    settings = _qualification_governed_contractor_settings(tmp_path)
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    sentinel = RuntimeError("injected startup failure")
    try:
        with pytest.raises(RuntimeError) as exc_info:
            with patch(
                "governed_contractor_application.host.factory.build_harness_host_runtime",
                side_effect=sentinel,
            ):
                with pytest.raises(ExecutionContinuationError) as writer_exc:
                    open_production_execution_continuation_state_store(
                        state_file,
                        missing_file_policy="empty",
                    )
                assert writer_exc.value.code is ExecutionContinuationErrorCode.STORE_QUERY_FAILED
                _strict_serving_app(session, settings=settings)
        assert exc_info.value is sentinel
        assert session.is_closed is True
        reopened = open_production_execution_continuation_state_store(
            state_file,
            missing_file_policy="empty",
        )
        reopened.close()
    finally:
        if not session._closed and not session.lifecycle._process_closed:
            session.close()


def test_launcher_owned_lifespan_attachment_failure_releases_writer_lease(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    install_host_llm_stub(monkeypatch)
    monkeypatch.setenv("INTERGRAX_RELATIONAL_DB", str(tmp_path / "relational.db"))
    sandbox_root = tmp_path / "r6-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))

    storage, _ = _storage_and_adapter(tmp_path)
    state_file = storage.continuation_state_file
    settings = _qualification_governed_contractor_settings(tmp_path)
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    sentinel = RuntimeError("injected lifespan attachment failure")
    try:
        with pytest.raises(RuntimeError) as exc_info:
            with patch(
                ("intergrax.applications._shared.strict_production_asgi_lifespan.apply_lifespans"),
                side_effect=sentinel,
            ):
                with pytest.raises(ExecutionContinuationError) as writer_exc:
                    open_production_execution_continuation_state_store(
                        state_file,
                        missing_file_policy="empty",
                    )
                assert writer_exc.value.code is ExecutionContinuationErrorCode.STORE_QUERY_FAILED
                _strict_serving_app(session, settings=settings)
        assert exc_info.value is sentinel
        assert session.is_closed is True
        reopened = open_production_execution_continuation_state_store(
            state_file,
            missing_file_policy="empty",
        )
        reopened.close()
    finally:
        if not session._closed and not session.lifecycle._process_closed:
            session.close()


def test_launcher_owned_startup_failure_cleanup_failure_preserves_both_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    sandbox_root = tmp_path / "r6-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))

    storage, _ = _storage_and_adapter(tmp_path)
    state_file = storage.continuation_state_file
    settings = _qualification_governed_contractor_settings(tmp_path)
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    startup_fail = RuntimeError("injected startup failure")
    cleanup_fail = RuntimeError("r6_startup_cleanup_fail")
    try:
        with (
            patch(
                "governed_contractor_application.host.factory.build_harness_host_runtime",
                side_effect=startup_fail,
            ),
            patch.object(
                ProductionProcessLifecycle,
                "close_process_resources",
                side_effect=cleanup_fail,
            ) as close_mock,
        ):
            with pytest.raises(ExceptionGroup) as exc_info:
                _strict_serving_app(session, settings=settings)
        close_mock.assert_called_once()
        errors = exc_info.value.exceptions
        assert len(errors) == 2
        assert errors[0] is startup_fail
        assert errors[1] is cleanup_fail
        assert session.is_closed is False
    finally:
        if not session._closed and not session.lifecycle._process_closed:
            session.close()
        reopened = open_production_execution_continuation_state_store(
            state_file,
            missing_file_policy="empty",
        )
        reopened.close()


def test_factory_shutdown_does_not_close_composition_owned_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    install_host_llm_stub(monkeypatch)
    monkeypatch.setenv("INTERGRAX_RELATIONAL_DB", str(tmp_path / "relational.db"))
    sandbox_root = tmp_path / "r6-sandbox"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(sandbox_root))

    storage, _ = _storage_and_adapter(tmp_path)
    state_file = storage.continuation_state_file
    settings = _qualification_governed_contractor_settings(tmp_path)
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        store = session.composition.execution_continuation_state_store
        app = create_governed_contractor_process_app(
            process_composition=session.composition,
            production_governance=session.lifecycle.governance,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
        )
        with TestClient(app, headers=strict_http_auth_headers()) as client:
            client.get("/health")
        with pytest.raises(ExecutionContinuationError) as writer_exc:
            open_production_execution_continuation_state_store(
                state_file,
                missing_file_policy="empty",
            )
        assert writer_exc.value.code is ExecutionContinuationErrorCode.STORE_QUERY_FAILED
        # ASGI factory teardown must not close the launcher-owned composition store.
        probe = PendingExecutionContinuation(
            continuation_id="cont_r6_factory_probe",
            identity=ExecutionContinuationIdentity(
                task_id=canonical_task_id_for_tests("r6-factory-probe"),
                run_id=canonical_run_id_for_tests("r6-factory-probe"),
                attempt_id=mint_attempt_id(),
                execution_id=mint_execution_id(),
            ),
            lifecycle_state=ExecutionContinuationLifecycleState.WAITING_FOR_HUMAN,
            revision=1,
            reason=ContinuationReason.SECURITY,
            pause_id="pause",
            human_request_id="hr",
        )
        assert store.begin_current_episode_if_predecessor_allows(probe)
    finally:
        if not session.lifecycle._process_closed:
            session.close()

    reopened = open_production_execution_continuation_state_store(
        state_file,
        missing_file_policy="empty",
    )
    reopened.close()


def test_strict_continuation_fail_closed_non_durable_unchanged() -> None:
    lab_store = InMemoryExecutionContinuationStateStore()
    with pytest.raises(ExecutionContinuationError) as exc:
        validate_execution_continuation_for_composition(
            production_mode=True,
            state_store=lab_store,
            continuation_explicitly_wired=False,
            continuation_disabled=False,
        )
    assert exc.value.code is ExecutionContinuationErrorCode.NON_DURABLE_CONTINUATION_STORE
