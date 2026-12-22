# © Artur Czarnecki. All rights reserved.

"""AFS-W7-10 — the lab sandbox tenant setting binds the sandbox session, not the host composition."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.integrations.providers.sandbox_host.e2b.bundle import create_e2b_sandbox_host
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.sandbox.hosted_session import LAB_ONLY_HOSTED_SANDBOX_TENANT_ID

from lab_application.host.settings import LabApplicationSettings, LabSandboxTenantBlankError

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _FakeSandboxHost:
    def create_session(self) -> dict[str, str]:
        return {"session_id": "remote-1", "status": "running"}

    def exec(self, session_id: str, command: str) -> dict[str, Any]:
        return {"exit_code": 0, "stdout": command, "stderr": ""}

    def upload_artifact(self, session_id: str, *, local_path: str, remote_name: str) -> dict[str, str]:
        return {"artifact_id": remote_name, "uri": f"hosted://{session_id}/{remote_name}"}

    def health(self) -> bool:
        return True


def _sandbox_host_profile() -> IntegrationProfile:
    return IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=_FakeSandboxHost()))


@pytest.mark.parametrize("sandbox_tenant", ["acme", None])
@pytest.mark.parametrize("composer", ["application", "registry"])
def test_lab_sandbox_session_carries_the_tenant_and_the_host_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, composer: str, sandbox_tenant: str | None
) -> None:
    import lab_application.host.factory as lab_factory
    import lab_application.host.wiring as lab_wiring

    module, name = (
        (lab_factory, "build_harness_host_runtime")
        if composer == "application"
        else (lab_wiring, "wire_application_environment")
    )
    real_manifest = module.build_lab_manifest
    real_compose = (
        lab_factory.build_harness_host_runtime if composer == "application" else lab_wiring.wire_application_environment
    )
    host_tenants: list[object] = []
    composed: list[Any] = []

    def _manifest(current):
        environment = lab_factory.build_lab_environment_profile(current)
        sandbox_host = _sandbox_host_profile().sandbox_host
        profile = environment.integration_profile.model_copy(update={"sandbox_host": sandbox_host})
        environment = environment.model_copy(update={"integration_profile": profile})
        return real_manifest(current).model_copy(update={"environment": environment})

    def _compose(*args, **kwargs):
        host_tenants.append(kwargs.get("tenant_id"))
        composed.append(real_compose(*args, **kwargs))
        return composed[-1]

    monkeypatch.setattr(module, "build_lab_manifest", _manifest)
    monkeypatch.setattr(module, name, _compose)
    settings = LabApplicationSettings(sandbox_tenant_id=sandbox_tenant)

    if composer == "application":
        lab_factory.create_lab_application(settings=settings, db_path=tmp_path / "lab.db")
        wiring = composed[0].env_wiring
    else:
        # This composer prefers the manifest-level profile, so the sandbox host is passed explicitly.
        profile = _manifest(settings).environment.integration_profile
        lab_wiring.build_lab_registry(settings=settings, integration_profile=profile)
        wiring = composed[0]

    assert host_tenants == [None]
    session = wiring.tool_wiring.wiring_context.sandbox_session
    assert session.tenant_id == (sandbox_tenant or LAB_ONLY_HOSTED_SANDBOX_TENANT_ID)


@pytest.mark.parametrize("blank", ["   ", "\t", ""])
def test_a_blank_sandbox_tenant_is_refused(blank: str) -> None:
    with pytest.raises(LabSandboxTenantBlankError, match="LAB_SANDBOX_TENANT_ID"):
        LabApplicationSettings(sandbox_tenant_id=blank)


def test_a_blank_sandbox_tenant_in_the_environment_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_SANDBOX_TENANT_ID", "   ")

    with pytest.raises(LabSandboxTenantBlankError, match="LAB_SANDBOX_TENANT_ID"):
        LabApplicationSettings.from_env()


def test_an_empty_sandbox_tenant_in_the_environment_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LAB_SANDBOX_TENANT_ID", "")

    assert LabApplicationSettings.from_env().sandbox_tenant_id is None


def test_lab_application_composes_with_a_named_sandbox_tenant(tmp_path: Path) -> None:
    from lab_application.host.factory import create_lab_application
    from lab_application.host.wiring import build_lab_registry

    settings = LabApplicationSettings(sandbox_tenant_id="acme")

    assert create_lab_application(settings=settings, db_path=tmp_path / "lab.db") is not None
    assert build_lab_registry(settings=settings) is not None
