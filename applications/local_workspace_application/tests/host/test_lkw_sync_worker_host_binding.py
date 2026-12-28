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

    assert _claims_job_of(_build_host(), "another-tenant")
