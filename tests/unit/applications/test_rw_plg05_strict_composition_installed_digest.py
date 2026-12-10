# © Artur Czarnecki. All rights reserved.

"""T-IGX-043-A amendment A4: strict host wiring composes the installed-digest resolver (FRZ-PLG-05).

NT-PLG-05-2..6. The fake distribution lives under ``tmp_path`` with a real ``RECORD``; the publisher
key is generated at run time. Entry points are in-process stubs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.applications._shared import environment_wiring, harness_host_runtime
from intergrax.applications._shared.security_assembly_resolver import SecurityAssemblyError
from intergrax.applications._shared.tool_wiring import ToolCatalogBootstrapError
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.context import bootstrap as context_bootstrap
from intergrax.core.catalog_bootstrap import reset_tier0_catalog_bootstrap_for_tests
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins import discovery
from intergrax.core.plugins.admission import PluginProvenanceAdmission
from intergrax.core.plugins.discovery import (
    EP_SECURITY_DEFENSES,
    EP_TOOLS,
    EntryPointSpec,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.integrations.registry.bootstrap import reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.runtime.security import defense_plugin_loader
from intergrax.runtime.security.defense_registry import reset_security_defense_registry_for_tests
from tests.unit.core.plugins.test_rw_supply_installed_file_digest import (
    _DIST,
    _EXTRA,
    _admission,
    _intact_digest,
    _write_distribution,
)

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit]

_PLUGIN_NAME = "acme"


class _StopWiring(Exception):
    """Ends the host wiring at the step a test replaces."""


def _reset_host_bootstrap_state() -> None:
    clear_catalog()
    reset_default_integrations_state()
    reset_tier0_catalog_bootstrap_for_tests()
    reset_entry_point_spec_cache_for_tests()
    reset_security_defense_registry_for_tests()


@pytest.fixture
def isolated_host_bootstrap() -> Iterator[None]:
    _reset_host_bootstrap_state()
    yield
    _reset_host_bootstrap_state()


def _spec(group: str) -> EntryPointSpec:
    return EntryPointSpec(name=_PLUGIN_NAME, group=group, value="acme_tool_plugin:Plugin", distribution=_DIST)


def _installed_plugin_admission(
    monkeypatch: pytest.MonkeyPatch,
    site: Path,
    *,
    altered: bool,
) -> PluginProvenanceAdmission:
    """Install the attested fake distribution and return an admission without a digest resolver."""
    _write_distribution(site)
    attested = _intact_digest(site)
    admission = dataclasses.replace(_admission(site, attested), installed_digest_resolver=None)
    if altered:
        (site / _EXTRA).write_bytes(b"def tool() -> int:\n    return 2\n")
    monkeypatch.syspath_prepend(str(site))
    return admission


def _lab_environment(*, strict: bool) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="plg05.host")
    if strict:
        env = env.model_copy(update={"meta": env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT})})
    assert (env.execution_mode is ExecutionMode.STRICT) is strict
    return env


def _stub_defense_entry_points(
    monkeypatch: pytest.MonkeyPatch,
    specs: tuple[EntryPointSpec, ...],
) -> list[str]:
    loaded: list[str] = []
    monkeypatch.setattr(defense_plugin_loader, "iter_entry_point_specs", lambda _group: specs)

    def _load(group: str, *, skip_names: frozenset[str] | None = None, **_kwargs: object) -> list[object]:
        loaded.extend(group for spec in specs if spec.name not in (skip_names or frozenset()))
        return []

    monkeypatch.setattr(defense_plugin_loader, "load_entry_point_targets", _load)
    return loaded


def _wire(env: ApplicationEnvironmentProfile, admission: PluginProvenanceAdmission) -> None:
    environment_wiring.wire_application_environment(
        build_lab_manifest(LabApplicationSettings.from_env()),
        env,
        conformance_check=False,
        plugin_provenance=admission,
    )


def _wire_up_to_context_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
    *,
    strict: bool,
    admission: PluginProvenanceAdmission,
) -> list[str]:
    """Run the host wiring through its security bootstrap; return the loaded defense groups."""
    loaded = _stub_defense_entry_points(monkeypatch, (_spec(EP_SECURITY_DEFENSES),))

    def _stop(**_kwargs: object) -> None:
        raise _StopWiring

    monkeypatch.setattr(environment_wiring, "bootstrap_application_context_catalog", _stop)
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    with pytest.raises(_StopWiring):
        _wire(_lab_environment(strict=strict), admission)
    return loaded


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_rw_plg05_strict_host_wiring_refuses_altered_installed_plugin_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    admission = _installed_plugin_admission(monkeypatch, tmp_path, altered=True)
    loaded = _stub_defense_entry_points(monkeypatch, (_spec(EP_SECURITY_DEFENSES),))

    def _stop(**_kwargs: object) -> None:
        raise _StopWiring

    monkeypatch.setattr(environment_wiring, "bootstrap_application_context_catalog", _stop)
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    refusal: SecurityAssemblyError | None = None
    try:
        _wire(_lab_environment(strict=True), admission)
    except _StopWiring:
        pass
    except SecurityAssemblyError as exc:
        refusal = exc

    assert loaded == [], "strict host loaded a plugin whose installed files were altered (FRZ-PLG-05)"
    assert refusal is not None
    assert f"security plugin admission rejected: {_PLUGIN_NAME}: plugin_provenance_invalid" in refusal.errors


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_rw_plg05_strict_host_wiring_admits_matching_installed_digest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    admission = _installed_plugin_admission(monkeypatch, tmp_path, altered=False)

    loaded = _wire_up_to_context_bootstrap(monkeypatch, strict=True, admission=admission)

    assert loaded == [EP_SECURITY_DEFENSES]


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_rw_plg05_lab_host_wiring_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    admission = _installed_plugin_admission(monkeypatch, tmp_path, altered=True)

    loaded = _wire_up_to_context_bootstrap(monkeypatch, strict=False, admission=admission)

    assert loaded == [EP_SECURITY_DEFENSES]


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_rw_plg05_strict_catalog_bootstrap_refuses_altered_tool_plugin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    admission = _installed_plugin_admission(monkeypatch, tmp_path, altered=True)
    _stub_defense_entry_points(monkeypatch, ())
    tool_specs = (_spec(EP_TOOLS),)
    monkeypatch.setattr(
        discovery,
        "iter_entry_point_specs",
        lambda group: tool_specs if group == EP_TOOLS else (),
    )
    monkeypatch.setattr(discovery, "load_entry_point_targets", lambda _group, **_kwargs: [])
    # The context catalog binds ``iter_entry_point_specs`` at import time; without this stub it
    # discovers plugin distributions installed in the ambient venv (hermetic, not venv-dependent).
    monkeypatch.setattr(context_bootstrap, "iter_entry_point_specs", lambda _group: ())

    def _stop(*_args: object, **_kwargs: object) -> None:
        raise _StopWiring

    monkeypatch.setattr(environment_wiring, "build_application_skill_wiring", _stop)
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")
    env = _lab_environment(strict=True)
    env = env.model_copy(update={"context_profile": env.context_profile.model_copy(update={"enable_rag": False})})

    with pytest.raises(ToolCatalogBootstrapError) as refusal:
        _wire(env, admission)

    assert f"tool plugin admission rejected: {_PLUGIN_NAME}: plugin_provenance_invalid" in str(refusal.value)


def test_rw_plg05_harness_forwards_plugin_provenance(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    admission = _installed_plugin_admission(monkeypatch, tmp_path, altered=False)
    forwarded: list[object] = []

    def _capture(*_args: object, **kwargs: object) -> None:
        forwarded.append(kwargs.get("plugin_provenance"))
        raise _StopWiring

    monkeypatch.setattr(harness_host_runtime, "wire_application_environment", _capture)

    with pytest.raises(_StopWiring):
        harness_host_runtime.build_harness_host_runtime(
            build_lab_manifest(LabApplicationSettings.from_env()),
            _lab_environment(strict=False),
            plugin_provenance=admission,
        )

    assert forwarded == [admission]
