# © Artur Czarnecki. All rights reserved.

"""PROD-Q-R1-R5 — real strict GCA startup (sanctioned path, unmocked harness)."""

from __future__ import annotations

from pathlib import Path

import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    resolve_dependency_concurrency_admission_configuration,
)
from intergrax.contracts.execution_continuation import (
    ExecutionContinuationError,
    ExecutionContinuationErrorCode,
)
from intergrax.runtime.execution.continuation.durability_policy import (
    validate_execution_continuation_for_composition,
)
from intergrax.runtime.execution.continuation.persistence import (
    InMemoryExecutionContinuationStateStore,
)
from starlette.testclient import TestClient
from testing_support.host_fixture_wiring import install_diagnostic_cursor_secret
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)

from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)

pytestmark = [pytest.mark.unit]


def test_sanctioned_process_app_real_harness_startup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
        _test_policy_bundle,
    )

    install_strict_serving_test_environment(monkeypatch, tmp_path)
    settings = strict_serving_settings(
        tmp_path,
        execution_tenant_id=_GCA_ENV,
        runtime_policy_bundle=_test_policy_bundle(),
    )
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
        )
        with TestClient(app) as client:
            assert client.app is app
            harness = app.state.harness_runtime
            assert harness is not None
            assert session.composition.provider_invocation_store is not None
            runtime_env = harness.env_wiring.build_context.environment
            admission = resolve_dependency_concurrency_admission_configuration(
                runtime_env.reliability_profile.dependency_concurrency_admission,
                production_mode=runtime_env.execution_mode.value == "strict",
            )
            assert admission is not None

            assert harness.orchestration_topology is not None
            assert harness.orchestration_topology.submission_port is not None
            assert session.composition.execution_continuation_state_store.is_durable is True
            assert harness.registry_projection_evidence is not None
    finally:
        close_strict_serving_session(session)


def test_sanctioned_process_app_fail_closed_second_writer_same_state_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_diagnostic_cursor_secret(monkeypatch)
    state_file = tmp_path / "continuation.json"
    first = open_production_execution_continuation_state_store(
        state_file,
        missing_file_policy="empty",
    )
    with pytest.raises(ExecutionContinuationError) as exc:
        open_production_execution_continuation_state_store(
            state_file,
            missing_file_policy="empty",
        )
    assert exc.value.code is ExecutionContinuationErrorCode.STORE_QUERY_FAILED
    first.close()


def test_strict_startup_fail_closed_on_non_durable_composition_store() -> None:
    lab_store = InMemoryExecutionContinuationStateStore()
    assert lab_store.is_durable is False
    with pytest.raises(ExecutionContinuationError) as exc:
        validate_execution_continuation_for_composition(
            production_mode=True,
            state_store=lab_store,
            continuation_explicitly_wired=False,
            continuation_disabled=False,
        )
    assert exc.value.code is ExecutionContinuationErrorCode.NON_DURABLE_CONTINUATION_STORE
