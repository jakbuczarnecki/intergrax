# © Artur Czarnecki. All rights reserved.

"""ECS-S5-42-A4B part 1 (EQOA-A4-027, OPD-08): no default tenant in lab, assistant, poc template.

A request or wiring without a tenant is refused with the existing typed error or the HTTP
validation error; it never falls into a shared tenant.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.registry import presets
from intergrax.integrations.registry.bootstrap import register_default_integrations
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.sandbox.hosted_session import HostedSandboxTenantRequiredError
from pydantic import ValidationError

from intergrax_assistant_application.host.factory import create_intergrax_assistant_application
from intergrax_assistant_application.serving.fastapi_router import IntergraxAssistantRunRequestV1
from lab_application.host.factory import create_lab_application
from lab_application.host.settings import LabApplicationSettings
from lab_application.host.tool_wiring import wire_lab_tools
from lab_application.serving.fastapi_router import LabRunRequestV1
from poc_template_application.host.factory import create_poc_template_application
from poc_template_application.serving.fastapi_router import PocTemplateRunRequestV1

pytestmark = [pytest.mark.unit]

_BODY = {"message": "hello", "capability": "echo.basic"}


@pytest.mark.parametrize(
    "model",
    [LabRunRequestV1, IntergraxAssistantRunRequestV1, PocTemplateRunRequestV1],
)
def test_run_request_without_tenant_is_refused(model: type) -> None:
    with pytest.raises(ValidationError):
        model(**_BODY)
    with pytest.raises(ValidationError):
        model(tenant_id="   ", **_BODY)
    assert model(tenant_id="t1", **_BODY).tenant_id == "t1"


def test_lab_route_without_tenant_is_422_and_with_tenant_runs(tmp_path) -> None:
    app = create_lab_application(
        settings=LabApplicationSettings(environment=ApiEnvironment.DEV),
        db_path=tmp_path / "trace.db",
        checkpoints_db_path=tmp_path / "lab.db",
        runtime_events_db_path=tmp_path / "events.db",
        experiments_db_path=tmp_path / "experiments.db",
    )
    client = TestClient(app)
    assert client.post("/v1/lab/run", json=_BODY).status_code == 422
    ok = client.post("/v1/lab/run", json={**_BODY, "tenant_id": "tenant-a"})
    assert ok.status_code == 200
    assert ok.json()["state"] == "completed"


def test_poc_template_route_without_tenant_is_422() -> None:
    client = TestClient(create_poc_template_application())
    assert client.post("/v1/poc_template/run", json=_BODY).status_code == 422


def test_assistant_route_without_tenant_is_422() -> None:
    client = TestClient(create_intergrax_assistant_application())
    assert client.post("/v1/intergrax_assistant/run", json=_BODY).status_code == 422


def test_lab_mcp_server_source_passes_no_default_tenant() -> None:
    """The MCP extra is optional; the static check runs everywhere."""
    import ast
    from pathlib import Path

    import lab_application.mcp as mcp_pkg

    tree = ast.parse((Path(mcp_pkg.__file__).parent / "server.py").read_text(encoding="utf-8"))
    values = [
        kw.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for kw in node.keywords
        if kw.arg == "default_tenant_id"
    ]
    assert len(values) == 1
    assert isinstance(values[0], ast.Constant)
    assert values[0].value == ""


def test_lab_mcp_run_agent_without_tenant_is_refused() -> None:
    pytest.importorskip("fastmcp")
    from fastmcp.exceptions import ToolError
    from intergrax.applications._shared.mcp_harness_principal import resolve_mcp_run_agent_identity
    from intergrax.applications._shared.mcp_identity_mode import McpIdentityMode

    with pytest.raises(ToolError, match="tenant_id is required"):
        resolve_mcp_run_agent_identity(
            harness_auth=None,
            asserted_tenant_id=None,
            asserted_user_id=None,
            default_tenant_id="",
            default_user_id="lab-user",
            identity_mode=McpIdentityMode.LOCAL_DEV_EXPLICIT,
        )


def _sandbox_profile() -> IntegrationProfile:
    register_default_integrations()
    profile = presets.harness_sandbox_stack()
    assert profile.slug_for_category(IntegrationCategory.SANDBOX_HOST.value) == "e2b"
    return profile


def test_lab_tool_wiring_with_sandbox_host_and_no_tenant_is_refused() -> None:
    with pytest.raises(HostedSandboxTenantRequiredError):
        wire_lab_tools(integration_profile=_sandbox_profile())
    with pytest.raises(HostedSandboxTenantRequiredError):
        wire_lab_tools(integration_profile=_sandbox_profile(), tenant_id="  ")


def test_lab_tool_wiring_without_sandbox_host_needs_no_tenant() -> None:
    assert wire_lab_tools() is not None
    assert wire_lab_tools(integration_profile=IntegrationProfile()) is not None


class _StopAfterTenantResolution(Exception):
    """Ends create_lab_application once the factory has reached the hosted sandbox session."""


def _lab_factory_with_sandbox_host(monkeypatch: pytest.MonkeyPatch, tmp_path, **settings_fields):
    """Run create_lab_application up to wire_lab_tools with a sandbox_host profile; return the recorded tenants."""
    import lab_application.host.factory as lab_factory
    import lab_application.host.tool_wiring as tool_wiring

    recorded: list[str] = []

    def _record(profile, *, tenant_id: str, task_id: str):
        recorded.append(tenant_id)
        raise _StopAfterTenantResolution

    real_wire = tool_wiring.wire_lab_tools

    def _wire_with_sandbox_profile(**kwargs):
        kwargs["integration_profile"] = _sandbox_profile()
        return real_wire(**kwargs)

    monkeypatch.setattr(tool_wiring, "resolve_hosted_sandbox_session", _record)
    monkeypatch.setattr(lab_factory, "wire_lab_tools", _wire_with_sandbox_profile)
    monkeypatch.setattr(
        "intergrax.applications._shared.mcp_import_guard.load_mcp_coupling",
        lambda: None,
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "intergrax.applications._shared.fastapi_mcp",
        type("_M", (), {"couple_harness_host_fastapi_with_mcp": staticmethod(lambda *a, **k: None)}),
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "lab_application.mcp.server",
        type("_S", (), {"build_lab_mcp_server": staticmethod(lambda **k: None)}),
    )
    settings = LabApplicationSettings(include_mcp=True, **settings_fields)
    return settings, recorded


def test_lab_application_with_sandbox_host_and_no_sandbox_tenant_refuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    settings, recorded = _lab_factory_with_sandbox_host(monkeypatch, tmp_path)
    assert settings.sandbox_tenant_id is None
    with pytest.raises(HostedSandboxTenantRequiredError, match="LAB_SANDBOX_TENANT_ID"):
        create_lab_application(settings=settings, db_path=tmp_path / "lab.db")
    assert recorded == []


def test_lab_application_hands_the_named_sandbox_tenant_to_the_hosted_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    settings, recorded = _lab_factory_with_sandbox_host(monkeypatch, tmp_path, sandbox_tenant_id="acme-sandbox")
    with pytest.raises(_StopAfterTenantResolution):
        create_lab_application(settings=settings, db_path=tmp_path / "lab.db")
    assert recorded == ["acme-sandbox"]


def test_lab_settings_read_the_sandbox_tenant_from_the_environment_without_a_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LAB_SANDBOX_TENANT_ID", raising=False)
    assert LabApplicationSettings.from_env().sandbox_tenant_id is None
    monkeypatch.setenv("LAB_SANDBOX_TENANT_ID", " acme-sandbox ")
    assert LabApplicationSettings.from_env().sandbox_tenant_id == "acme-sandbox"
