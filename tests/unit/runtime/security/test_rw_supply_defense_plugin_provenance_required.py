# © Artur Czarnecki. All rights reserved.

"""T-IGX-051-B Part D: a strict root refuses unattested security-defense plugins (FRZ-SEC-06).

NT-SEC-06-1 drives the loader. NT-SEC-06-1b builds a strict root through ``environment_wiring.py``
(host gap G-05, taken into the write set by Amendment A1, plan section 18); node 1c is its
non-STRICT control. The entry points are in-process stubs.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import pytest
from intergrax.applications._shared import environment_wiring
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.catalog_bootstrap import reset_tier0_catalog_bootstrap_for_tests
from intergrax.core.plugin_env import INTERGRAX_DISCOVER_PLUGINS_ENV
from intergrax.core.plugins.discovery import (
    EP_SECURITY_DEFENSES,
    EntryPointSpec,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.integrations.registry.bootstrap import reset_default_integrations_state
from intergrax.integrations.registry.catalog import clear_catalog
from intergrax.runtime.security import defense_plugin_loader
from intergrax.runtime.security.defense_registry import reset_security_defense_registry_for_tests

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit]


class _StopAfterSecurityBootstrap(Exception):
    """Ends the host wiring right after its security bootstrap step."""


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


def _wire_up_to_security_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
    *,
    strict: bool,
    product: bool = False,
) -> tuple[list[str], SecurityConfigurationError | None]:
    """Run the host wiring with discovery on and no provenance; return loaded groups and the refusal."""
    spec = EntryPointSpec(
        name="unattested-defense",
        group=EP_SECURITY_DEFENSES,
        value="unattested_defense:Plugin",
        distribution="unattested-defense",
    )
    loaded: list[str] = []
    monkeypatch.setattr(defense_plugin_loader, "iter_entry_point_specs", lambda _group: (spec,))

    def _load(group: str, **_kwargs: object) -> list[object]:
        loaded.append(group)
        return []

    monkeypatch.setattr(defense_plugin_loader, "load_entry_point_targets", _load)

    def _stop(**_kwargs: object) -> None:
        raise _StopAfterSecurityBootstrap

    monkeypatch.setattr(environment_wiring, "bootstrap_application_context_catalog", _stop)
    monkeypatch.setenv(INTERGRAX_DISCOVER_PLUGINS_ENV, "1")

    settings = LabApplicationSettings.from_env()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec.provenance.host")
    if strict:
        env = env.model_copy(update={"meta": env.meta.model_copy(update={"execution_mode": ExecutionMode.STRICT})})
    if product:
        env = env.model_copy(
            update={"meta": env.meta.model_copy(update={"application_profile": ApplicationProfile.PRODUCT})}
        )
        assert env.execution_mode is not ExecutionMode.STRICT
    assert (env.execution_mode is ExecutionMode.STRICT) is strict

    try:
        environment_wiring.wire_application_environment(build_lab_manifest(settings), env, conformance_check=False)
    except _StopAfterSecurityBootstrap:
        return loaded, None
    except SecurityConfigurationError as exc:
        return loaded, exc
    raise AssertionError("host wiring did not reach the context catalog bootstrap")


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_sec_06_1b_strict_environment_wiring_requires_provenance(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded, refusal = _wire_up_to_security_bootstrap(monkeypatch, strict=True)

    assert loaded == [], "strict root loaded an unattested security-defense entry point (FRZ-SEC-06)"
    assert refusal is not None
    assert refusal.reason_code == PLUGIN_TRUST_POLICY_MISSING


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_sec_06_1d_product_non_strict_environment_wiring_requires_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded, refusal = _wire_up_to_security_bootstrap(monkeypatch, strict=False, product=True)

    assert loaded == [], "PRODUCT non-STRICT root loaded an unattested security-defense entry point (SEC-06)"
    assert refusal is not None
    assert refusal.reason_code == PLUGIN_TRUST_POLICY_MISSING


@pytest.mark.usefixtures("isolated_host_bootstrap")
def test_sec_06_1c_non_strict_environment_wiring_still_loads_defense_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded, refusal = _wire_up_to_security_bootstrap(monkeypatch, strict=False)

    assert refusal is None
    assert loaded == [EP_SECURITY_DEFENSES]


def test_sec_06_1_strict_root_refuses_unattested_defense_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = EntryPointSpec(
        name="unattested-defense",
        group=EP_SECURITY_DEFENSES,
        value="unattested_defense:Plugin",
        distribution="unattested-defense",
    )
    loaded: list[str] = []
    monkeypatch.setattr(defense_plugin_loader, "iter_entry_point_specs", lambda _group: (spec,))

    def _load(group: str, **_kwargs: object) -> list[object]:
        loaded.append(group)
        return []

    monkeypatch.setattr(defense_plugin_loader, "load_entry_point_targets", _load)
    policy_type = defense_plugin_loader.SecurityDefenseAdmissionPolicy
    assert "require_provenance" in {f.name for f in dataclasses.fields(policy_type)}, (
        "a strict root cannot require provenance for security-defense plugins (FRZ-SEC-06)"
    )
    policy = dataclasses.replace(policy_type(), require_provenance=True)

    with pytest.raises(SecurityConfigurationError) as excinfo:
        defense_plugin_loader.load_security_defense_plugin_report(discover_entry_points=True, admission=policy)
    assert excinfo.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert loaded == []

    # Lab default and discovery off stay unchanged.
    defense_plugin_loader.load_security_defense_plugin_report(discover_entry_points=False, admission=policy)
    defense_plugin_loader.load_security_defense_plugin_report(discover_entry_points=True, admission=policy_type())
    assert loaded == [EP_SECURITY_DEFENSES]
