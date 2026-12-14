# © Artur Czarnecki. All rights reserved.

"""EDER-F-0116: configuration cannot lower the import posture below the manifest profile.

A ``PRODUCT`` manifest paired with a ``LAB`` / non-``STRICT`` environment must still get the
guarded import policy, both from ``import_policy_for_manifest`` and in the build context.
"""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest
from intergrax.applications._shared.import_policy import UNRESTRICTED, import_policy_for_manifest
from intergrax.applications._shared.wiring import build_agent_from_binding
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.errors import AgentImportError
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest

pytestmark = [pytest.mark.unit]

_SYNTH_PATH = "zz_synth_floor.agent.Agent"


def _lab_relaxed_env() -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults()
    assert env.application_profile is ApplicationProfile.LAB
    assert env.execution_mode is not ExecutionMode.STRICT
    return env


def _product_manifest(binding: AgentBinding, environment: ApplicationEnvironmentProfile | None) -> ApplicationManifest:
    manifest = ApplicationManifest.product(
        app_id="floor_product",
        name="Floor product",
        agents=[binding],
        route_prefix="/v1/floor",
        env_prefix="FLOOR_",
        environment=environment,
    )
    assert manifest.profile is ApplicationProfile.PRODUCT
    return manifest


def _binding() -> AgentBinding:
    return AgentBinding.deserialize(import_path=_SYNTH_PATH, contract_id="zz_floor")


def test_nt_floor_01_product_manifest_with_lab_environment_gets_guarded_policy() -> None:
    manifest = _product_manifest(_binding(), _lab_relaxed_env())
    policy = import_policy_for_manifest(manifest)
    assert policy is not UNRESTRICTED
    assert policy.fail_closed is True


def test_nt_floor_02_build_context_refuses_unregistered_import_under_lab_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binding = _binding()
    manifest = _product_manifest(binding, _lab_relaxed_env())
    calls: list[str] = []
    real_import = importlib.import_module

    def _recording(name: str, package: str | None = None) -> ModuleType:
        calls.append(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _recording)
    for ctx in (
        ApplicationBuildContext.for_manifest(manifest),
        ApplicationBuildContext.for_manifest(manifest, environment=_lab_relaxed_env()),
    ):
        with pytest.raises(AgentImportError):
            build_agent_from_binding(binding, ctx)
    assert [name for name in calls if name.startswith("zz_synth")] == []


def test_ctl_floor_03_lab_manifest_with_lab_environment_stays_unrestricted() -> None:
    manifest = ApplicationManifest.lab(app_id="floor_lab", name="Floor lab", agents=[_binding()])
    assert import_policy_for_manifest(manifest) is UNRESTRICTED
    assert import_policy_for_manifest(manifest, _lab_relaxed_env()) is UNRESTRICTED
