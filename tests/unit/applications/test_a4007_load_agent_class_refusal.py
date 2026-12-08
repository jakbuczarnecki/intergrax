# © Artur Czarnecki. All rights reserved.

"""A4-007: ``load_agent_class`` imports only packages named by a registered product manifest."""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest
from intergrax.applications._shared import import_policy
from intergrax.applications._shared.wiring import load_agent_class
from intergrax.applications.contracts.errors import AgentImportError
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit]

_REGISTERED_PATH = "echo.echo_agent.EchoAgent"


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


@pytest.mark.parametrize(
    "import_path",
    ["zz_synth_t2.agent.Agent", "applications.zz_synth.host.Agent", "agents.zz_synth.agent.Agent"],
)
def test_unregistered_path_is_refused_before_import(monkeypatch: pytest.MonkeyPatch, import_path: str) -> None:
    _register(monkeypatch, _REGISTERED_PATH)
    calls = _record_imports(monkeypatch)

    with pytest.raises(AgentImportError):
        load_agent_class(import_path)

    assert import_path.rpartition(".")[0] not in calls


def test_empty_registry_permits_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch)
    calls = _record_imports(monkeypatch)

    with pytest.raises(AgentImportError):
        load_agent_class(_REGISTERED_PATH)

    assert "echo.echo_agent" not in calls


def test_registered_path_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    _register(monkeypatch, _REGISTERED_PATH)

    assert load_agent_class(_REGISTERED_PATH) is EchoAgent
