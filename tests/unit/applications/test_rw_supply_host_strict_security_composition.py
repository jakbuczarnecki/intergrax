# © Artur Czarnecki. All rights reserved.

"""AFS-W3-13 / NT-RW-SUP-08: a production host factory composes the D6 strict security controls (G-09).

``build_harness_host_runtime`` must call ``assert_strict_security_configuration`` for a PRODUCT
profile, so a missing or weak signing secret refuses the host instead of being validated only in
isolation (EX-D6-02, F-D6-04). Secrets are generated at run time and never printed.
"""

from __future__ import annotations

import secrets

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.security.security_configuration import SIGNING_SECRET_MISSING, SecurityConfigurationError

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit]

_SECRET_ENV = "INTERGRAX_CRITICAL_ACTION_SIGNING_KEY"


def _product_env() -> ApplicationEnvironmentProfile:
    return ApplicationEnvironmentProfile.product_defaults(profile_id="afs.w3.13.host")


def _build_product_host() -> object:
    settings = LabApplicationSettings(include_echo=True, include_mock_agents=False)
    return build_harness_host_runtime(
        build_lab_manifest(settings),
        _product_env(),
        settings=settings,
        use_in_memory_trace=True,
    )


def test_sup_08a_product_host_without_signing_secret_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(_SECRET_ENV, raising=False)
    with pytest.raises(SecurityConfigurationError) as excinfo:
        _build_product_host()
    assert excinfo.value.reason_code == SIGNING_SECRET_MISSING


def test_sup_08b_non_strict_lab_host_is_not_gated() -> None:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="afs.w3.13.lab")
    assert env.execution_mode is not ExecutionMode.STRICT
    settings = LabApplicationSettings(include_echo=True, include_mock_agents=False)
    runtime = build_harness_host_runtime(build_lab_manifest(settings), env, settings=settings, use_in_memory_trace=True)
    assert runtime.execution is not None


def test_sup_08c_weak_secret_value_is_never_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    weak = secrets.token_hex(4)
    monkeypatch.setenv(_SECRET_ENV, weak)
    with pytest.raises(SecurityConfigurationError) as excinfo:
        _build_product_host()
    assert weak not in str(excinfo.value)
