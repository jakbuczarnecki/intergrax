# © Artur Czarnecki. All rights reserved.

"""One LKW host serves one tenant: execution and request authority refuse another."""

from __future__ import annotations

import pytest
from fastapi import HTTPException, Request
from intergrax.applications._shared.host_tenant_gate import HostTenantRefused
from intergrax.runtime.execution import host_task
from intergrax.runtime.task.task import Task

from local_workspace_application.host.host_runtime_composition import (
    build_local_workspace_harness_host_runtime,
    build_local_workspace_host_environment,
)
from local_workspace_application.serving import tenant_authority
from local_workspace_application.tests.lkw_ac3_projection import build_lkw_test_registry_projection
from local_workspace_application.tests.lkw_test_composition import (  # noqa: F401
    LKW_TEST_HOST_TENANT_ID,
    lkw_strict_host,
    lkw_test_settings,
)

pytestmark = pytest.mark.unit


class _Admitted(RuntimeError):
    """Raised right after the tenant gate, so an admitted task runs nothing."""


@pytest.mark.usefixtures("lkw_strict_host")
async def test_host_execution_serves_only_the_host_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    def _admitted(*_args: object, **_kwargs: object) -> None:
        raise _Admitted

    settings = lkw_test_settings(host_tenant_id=LKW_TEST_HOST_TENANT_ID)
    composition = build_local_workspace_harness_host_runtime(
        settings=settings,
        registry_projection=build_lkw_test_registry_projection(settings),
        environment=build_local_workspace_host_environment(settings),
    )
    monkeypatch.setattr(host_task, "resolve_task_execution_capabilities", _admitted)
    execution = composition.runtime.execution

    with pytest.raises(HostTenantRefused, match="host_tenant_mismatch"):
        await execution.execute(Task(tenant_id="tenant-foreign", user_id="u", message="hello"))
    with pytest.raises(_Admitted):
        await execution.execute(Task(tenant_id=LKW_TEST_HOST_TENANT_ID, user_id="u", message="hello"))


def test_request_authority_refuses_a_principal_of_another_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    authority = tenant_authority.LkwTenantAuthority(host_bound_tenant_id="host-tenant")
    request = Request({"type": "http"})

    monkeypatch.setattr(tenant_authority, "_verified_tenant_id", lambda _request: "host-tenant")
    assert authority.resolve(request) == "host-tenant"

    monkeypatch.setattr(tenant_authority, "_verified_tenant_id", lambda _request: "tenant-foreign")
    with pytest.raises(HTTPException) as refused:
        authority.resolve(request)
    assert (refused.value.status_code, refused.value.detail) == (403, "principal_tenant_not_host_tenant")
