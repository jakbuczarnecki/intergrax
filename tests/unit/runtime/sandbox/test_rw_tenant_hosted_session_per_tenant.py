# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from intergrax.applications._shared import environment_wiring
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications._shared.sandbox_host_wiring import resolve_hosted_sandbox_session
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.environment_profile.sub_profiles import MemoryProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.integrations.providers.sandbox_host.e2b.bundle import create_e2b_sandbox_host
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.sandbox.hosted_session import (
    LAB_ONLY_HOSTED_SANDBOX_TASK_ID,
    LAB_ONLY_HOSTED_SANDBOX_TENANT_ID,
    HostedSandboxSession,
    HostedSandboxTenantRequiredError,
)

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = pytest.mark.unit


class _FakeSandboxHost:
    def __init__(self) -> None:
        self.sessions: list[dict[str, str]] = []

    def create_session(self) -> dict[str, str]:
        session = {"session_id": f"remote-{len(self.sessions) + 1}", "status": "running"}
        self.sessions.append(session)
        return session

    def exec(self, session_id: str, command: str) -> dict[str, Any]:
        return {"exit_code": 0, "stdout": command, "stderr": ""}

    def upload_artifact(self, session_id: str, *, local_path: str, remote_name: str) -> dict[str, str]:
        return {"artifact_id": remote_name, "uri": f"hosted://{session_id}/{remote_name}"}

    def health(self) -> bool:
        return True


def _no_llm_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    # Composition under test needs no model; the optional adapter resolution is stubbed out.
    monkeypatch.setattr(environment_wiring, "resolve_optional_environment_llm_adapter", lambda env, **_: None)


def _bare_env(profile_id: str, mode: ExecutionMode) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id=profile_id)
    return env.model_copy(
        update={
            "meta": env.meta.model_copy(update={"execution_mode": mode}),
            "context_profile": env.context_profile.model_copy(
                update={"enable_rag": False, "enable_websearch": False},
            ),
            "memory_profile": MemoryProfile(
                enable_user_memory=False,
                enable_org_memory=False,
                enable_long_term_memory=False,
                enable_task_memory=False,
            ),
        },
    )


def test_ten_01c_strict_host_without_tenant_refused() -> None:
    manifest = build_lab_manifest(LabApplicationSettings.from_env())
    env = _bare_env("tenant.01c.strict", ExecutionMode.STRICT)
    profile = IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=_FakeSandboxHost()))
    with pytest.raises(HostedSandboxTenantRequiredError, match="host tenant"):
        wire_application_environment(
            manifest,
            env,
            integration_profile=profile,
            tenant_id=None,
            conformance_check=False,
        )


def test_ten_01d_blank_labels_refused() -> None:
    backend = create_e2b_sandbox_host(client=_FakeSandboxHost())
    with pytest.raises(ValueError, match="tenant_id"):
        HostedSandboxSession.open(backend, tenant_id="  ", task_id="task")
    with pytest.raises(ValueError, match="task_id"):
        HostedSandboxSession.open(backend, tenant_id="tenant", task_id="")


def test_ten_01a_host_opens_session_under_host_tenant() -> None:
    profile = IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=_FakeSandboxHost()))
    session = resolve_hosted_sandbox_session(profile, tenant_id="tenant-a", task_id="my_lab")
    assert session is not None
    assert session.tenant_id == "tenant-a"
    assert session.task_id == "my_lab"
    assert session.tenant_id != LAB_ONLY_HOSTED_SANDBOX_TENANT_ID
    assert session.task_id != LAB_ONLY_HOSTED_SANDBOX_TASK_ID


def test_ten_01b_two_tenants_two_backend_sessions() -> None:
    fake = _FakeSandboxHost()
    profile = IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=fake))
    first = resolve_hosted_sandbox_session(profile, tenant_id="tenant-a", task_id="lab_a")
    second = resolve_hosted_sandbox_session(profile, tenant_id="tenant-b", task_id="lab_b")
    assert first is not None and second is not None
    assert first.tenant_id == "tenant-a"
    assert second.tenant_id == "tenant-b"
    assert len(fake.sessions) == 2


def test_ten_01e_injected_session_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_llm_adapter(monkeypatch)
    fake = _FakeSandboxHost()
    profile = IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=fake))
    injected = HostedSandboxSession.open(
        create_e2b_sandbox_host(client=_FakeSandboxHost()), tenant_id="tenant-a", task_id="injected"
    )
    wiring = wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        _bare_env("tenant.01e.balanced", ExecutionMode.BALANCED),
        integration_profile=profile,
        tenant_id="tenant-a",
        sandbox_session=injected,
        conformance_check=False,
    )
    assert wiring.tool_wiring.wiring_context.sandbox_session is injected
    assert fake.sessions == []


def test_ten_01f_strict_host_without_sandbox_host_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _no_llm_adapter(monkeypatch)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    wiring = wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        _bare_env("tenant.01f.strict", ExecutionMode.STRICT),
        integration_profile=IntegrationProfile(),
        tenant_id="tenant.01f",
        conformance_check=False,
    )
    assert wiring.tool_wiring.wiring_context.sandbox_session is None


@pytest.mark.parametrize(("raw", "expected"), [(" tenant-a ", "tenant-a"), ("   ", None)])
def test_ten_01g_host_tenant_normalized_once(monkeypatch: pytest.MonkeyPatch, raw: str, expected: str | None) -> None:
    _no_llm_adapter(monkeypatch)
    wiring = wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        _bare_env("tenant.01g.balanced", ExecutionMode.BALANCED),
        integration_profile=IntegrationProfile(),
        tenant_id=raw,
        conformance_check=False,
    )
    assert wiring.tool_wiring.wiring_context.tenant_id == expected


def test_ten_01h_strict_host_without_tenant_refuses_injected_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An injected session is bound to a tenant; a fail-closed host without a tenant cannot verify that binding.
    _no_llm_adapter(monkeypatch)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    fake = _FakeSandboxHost()
    injected = HostedSandboxSession.open(
        create_e2b_sandbox_host(client=_FakeSandboxHost()), tenant_id="tenant-a", task_id="injected"
    )
    with pytest.raises(HostedSandboxTenantRequiredError, match="injected sandbox session requires a host tenant"):
        wire_application_environment(
            build_lab_manifest(LabApplicationSettings.from_env()),
            _bare_env("tenant.01h.strict", ExecutionMode.STRICT),
            integration_profile=IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=fake)),
            tenant_id=None,
            sandbox_session=injected,
            conformance_check=False,
        )
    assert fake.sessions == []


@pytest.mark.parametrize("mode", [ExecutionMode.BALANCED, ExecutionMode.STRICT])
def test_ten_01i_injected_session_of_other_tenant_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: ExecutionMode
) -> None:
    _no_llm_adapter(monkeypatch)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    injected = HostedSandboxSession.open(
        create_e2b_sandbox_host(client=_FakeSandboxHost()), tenant_id="tenant-a", task_id="injected"
    )
    with pytest.raises(ValueError, match="injected_sandbox_tenant_mismatch"):
        wire_application_environment(
            build_lab_manifest(LabApplicationSettings.from_env()),
            _bare_env(f"tenant.01i.{mode.value}", mode),
            integration_profile=IntegrationProfile(),
            tenant_id="tenant-b",
            sandbox_session=injected,
            conformance_check=False,
        )


@pytest.mark.parametrize("session_tenant", [None])
def test_ten_01j_injected_session_without_string_tenant_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, session_tenant: object
) -> None:
    _no_llm_adapter(monkeypatch)
    monkeypatch.setenv("INTERGRAX_SANDBOX_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="injected_sandbox_tenant_mismatch"):
        wire_application_environment(
            build_lab_manifest(LabApplicationSettings.from_env()),
            _bare_env("tenant.01j.balanced", ExecutionMode.BALANCED),
            integration_profile=IntegrationProfile(),
            tenant_id="tenant-b",
            sandbox_session=SimpleNamespace(tenant_id=session_tenant),
            conformance_check=False,
        )
