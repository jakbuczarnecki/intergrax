# © Artur Czarnecki. All rights reserved.

"""The composed LKW host binds its sync worker to its tenant exactly when it refuses other tenants."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.execution_mode import ExecutionMode
from intergrax.queueing.contracts.task_queue import TaskRequest

from local_workspace_application.host import factory
from local_workspace_application.host.host_runtime_composition import (
    LocalWorkspaceHostRuntimeAuthorityError,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.serving.tenant_authority import LkwTenantAuthority
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (
    lkw_strict_host,
)

__all__ = ["lkw_strict_host"]

pytestmark = pytest.mark.unit


def _build_host() -> FastAPI:
    settings = LocalWorkspaceBackendSettings.from_env()
    return factory.create_local_workspace_backend_app(
        registry_projection=build_lkw_test_registry_projection(settings), settings=settings
    )


def _claims_job_of(app: FastAPI, tenant_id: str) -> bool:
    runtime = app.state.lkw_managed_workspace_sync_runtime
    runtime.stop()
    runtime.message_bus.enqueue(
        TaskRequest(tenant_id=tenant_id, run_id=f"claim-{tenant_id}", task_name="claim.check", payload=b"{}")
    )
    return runtime.worker.drain_once() == 1


def test_fail_closed_host_claims_only_its_tenants_jobs(lkw_strict_host: str) -> None:
    app = _build_host()

    assert not _claims_job_of(app, "another-tenant")
    assert _claims_job_of(app, lkw_strict_host)


def test_laboratory_authority_leaves_the_worker_unbound(lkw_strict_host: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # A laboratory authority accepts client-named tenants, so the worker must serve them. The factory cannot
    # compose a non-strict host (manifest development assembly refuses its registry projection), so only the
    # posture the tenant authority reads is made laboratory here.
    shipped = factory.build_lkw_tenant_authority

    def _laboratory(
        env: ApplicationEnvironmentProfile, *, host_tenant_id: str | None, api_key_configured: bool
    ) -> LkwTenantAuthority:
        laboratory = env.model_copy(
            update={"execution_mode": ExecutionMode.BALANCED, "application_profile": ApplicationProfile.LAB}
        )
        assert not wiring_fails_closed(laboratory)
        return shipped(laboratory, host_tenant_id=host_tenant_id, api_key_configured=api_key_configured)

    monkeypatch.setattr(factory, "build_lkw_tenant_authority", _laboratory)
    monkeypatch.setenv("LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS", "another-tenant")
    monkeypatch.setenv("LOCAL_WORKSPACE_SLACK_TENANT_ID", "third-tenant")

    assert _claims_job_of(_build_host(), "another-tenant")


@pytest.mark.parametrize(
    "setting",
    ["LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS", "LOCAL_WORKSPACE_SLACK_TENANT_ID"],
)
def test_fail_closed_host_refuses_a_recovery_list_naming_another_tenant(
    lkw_strict_host: str, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    monkeypatch.setenv(setting, "another-tenant")

    with pytest.raises(LocalWorkspaceHostRuntimeAuthorityError, match=setting) as refused:
        _build_host()

    assert "another-tenant" not in str(refused.value)
    assert lkw_strict_host not in str(refused.value)


def test_fail_closed_host_accepts_a_recovery_list_naming_its_own_tenant(
    lkw_strict_host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_TENANT_CONNECTION_BOOTSTRAP_TENANT_IDS", lkw_strict_host)
    monkeypatch.setenv("LOCAL_WORKSPACE_SLACK_TENANT_ID", lkw_strict_host)

    assert not _claims_job_of(_build_host(), "another-tenant")


def test_fail_closed_host_refuses_an_enabled_file_watcher_of_another_tenant(
    lkw_strict_host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_ENABLED", "true")
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID", "another-tenant")

    with pytest.raises(LocalWorkspaceHostRuntimeAuthorityError, match="FILE_WATCHER_TENANT_ID") as refused:
        _build_host()

    assert "another-tenant" not in str(refused.value)


@pytest.mark.parametrize(("enabled", "tenant_id"), [("false", "another-tenant"), ("true", None)])
def test_fail_closed_host_accepts_a_file_watcher_that_is_off_or_its_own(
    lkw_strict_host: str, monkeypatch: pytest.MonkeyPatch, enabled: str, tenant_id: str | None
) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_ENABLED", enabled)
    monkeypatch.setenv("LOCAL_WORKSPACE_FILE_WATCHER_TENANT_ID", tenant_id or lkw_strict_host)

    _build_host()
