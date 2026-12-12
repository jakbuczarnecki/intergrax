# © Artur Czarnecki. All rights reserved.

"""A4-007: roster certification imports only packages named by a registered product manifest."""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest
from intergrax.applications._shared import import_policy
from intergrax.applications._shared.agent_certification_wiring import (
    apply_roster_agent_governance,
    materialize_roster_certifications_for_agents,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.errors import AgentImportError
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest

pytestmark = [pytest.mark.unit]

_REGISTERED_PATH = "echo.echo_agent.EchoAgent"
_SYNTH_PATH = "zz_synth_t2.agent.Agent"


def _register(monkeypatch: pytest.MonkeyPatch, *import_paths: str) -> None:
    manifests = [
        (
            f"product_{index}",
            ApplicationManifest.lab(
                app_id=f"product_{index}",
                name="Product",
                agents=[AgentBinding(import_path=path)],
            ),
        )
        for index, path in enumerate(import_paths)
    ]
    monkeypatch.setattr(import_policy, "iter_product_manifests", lambda: iter(manifests))


def _record_imports(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    real_import = importlib.import_module

    def _recording(name: str, package: str | None = None) -> ModuleType:
        calls.append(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _recording)
    return calls


def test_unregistered_serialized_binding_is_refused_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch, _REGISTERED_PATH)
    calls = _record_imports(monkeypatch)
    binding = AgentBinding.deserialize(import_path=_SYNTH_PATH, contract_id="zz_synth")

    with pytest.raises(AgentImportError, match="outside the allowlist"):
        materialize_roster_certifications_for_agents([binding], app_id="demo")

    assert "zz_synth_t2.agent" not in calls


def test_environment_governance_refuses_serialized_binding_with_empty_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _register(monkeypatch)
    calls = _record_imports(monkeypatch)
    binding = AgentBinding.deserialize(import_path=_REGISTERED_PATH, contract_id="echo")
    env = ApplicationEnvironmentProfile.product_defaults(profile_id="a4007.product")

    with pytest.raises(AgentImportError):
        apply_roster_agent_governance(env, agents=[binding], app_id="demo")

    assert "echo.echo_agent" not in calls


def test_registered_serialized_binding_is_certified(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch, _REGISTERED_PATH)
    binding = AgentBinding.deserialize(import_path=_REGISTERED_PATH, contract_id="echo")

    profile = materialize_roster_certifications_for_agents([binding], app_id="demo")

    assert [record.agent_id for record in profile.certifications] == ["echo"]
