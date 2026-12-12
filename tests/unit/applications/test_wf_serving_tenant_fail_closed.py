# © Artur Czarnecki. All rights reserved.

"""NT-WF-A07: LKW serving rejects a request without a tenant; it never becomes 'default'."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from local_workspace_application.serving.fastapi_router import mount_local_workspace_routes

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "tenant_fields",
    [{}, {"tenant_id": None}, {"tenant_id": ""}, {"tenant_id": "   "}],
    ids=["missing", "null", "empty", "whitespace"],
)
def test_run_without_tenant_is_rejected_before_execution(tenant_fields: dict[str, object]) -> None:
    executor = MagicMock()
    executor.execute = AsyncMock()
    app = FastAPI()
    mount_local_workspace_routes(app, task_executor=executor, registry=MagicMock())

    response = TestClient(app, raise_server_exceptions=False).post(
        "/v1/local_workspace/run",
        json={"message": "hello", "capability": "local.workspace.search", **tenant_fields},
    )

    assert response.status_code == 422
    executor.execute.assert_not_awaited()


def _env(*, product: bool, strict: bool):
    from intergrax.applications.contracts.application_host import ApplicationProfile
    from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
    from intergrax.applications.contracts.execution_mode import ExecutionMode

    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="ten10.posture")
    update: dict[str, object] = {}
    if product:
        update["application_profile"] = ApplicationProfile.PRODUCT
    update["execution_mode"] = ExecutionMode.STRICT if strict else ExecutionMode.BALANCED
    return env.model_copy(update={"meta": env.meta.model_copy(update=update)})


@pytest.mark.parametrize(
    ("product", "strict", "bound"),
    [(True, False, True), (False, True, True), (True, True, True), (False, False, False)],
    ids=["product-balanced", "lab-strict", "product-strict", "lab-balanced"],
)
def test_ten_10_lkw_tenant_authority_binds_host_tenant_on_every_fail_closed_posture(
    product: bool, strict: bool, bound: bool
) -> None:
    from local_workspace_application.host.factory import build_lkw_tenant_authority

    authority = build_lkw_tenant_authority(
        _env(product=product, strict=strict),
        host_tenant_id="tenant-host",
        api_key_configured=True,
    )

    assert (authority.host_bound_tenant_id == "tenant-host") is bound
    assert authority.require_authenticated_principal is bound
