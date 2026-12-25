# © Artur Czarnecki. All rights reserved.

"""SEC-06 (OD-PDC-SCOPE-07): policy rule and policy definition entry points require provenance.

The distributions are real and published on ``sys.path``; nothing is stubbed. ``wire_policy_bundle``
is the root entry point of both groups.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from intergrax.applications._shared.policy_wiring import wire_policy_bundle
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PolicyRulesProfile,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.discovery import (
    EP_POLICY_DEFINITIONS,
    EP_POLICY_RULES,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from tests.support.entry_point_distribution import publish_entry_point_distribution

pytestmark = [pytest.mark.unit]

_GROUPS = [EP_POLICY_RULES, EP_POLICY_DEFINITIONS]


@pytest.fixture(params=_GROUPS, ids=["rules", "definitions"])
def published_module(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    module = f"sec06_policy_{uuid.uuid4().hex}"
    publish_entry_point_distribution(tmp_path, group=request.param, name="sec06", module=module)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("INTERGRAX_DISCOVER_PLUGINS", "1")
    reset_entry_point_spec_cache_for_tests()
    yield module
    reset_entry_point_spec_cache_for_tests()
    sys.modules.pop(module, None)


def _environment(
    *, execution_mode: ExecutionMode | None, application_profile: ApplicationProfile | None
) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.policy")
    meta: dict[str, object] = {}
    if execution_mode is not None:
        meta["execution_mode"] = execution_mode
    if application_profile is not None:
        meta["application_profile"] = application_profile
    env = env.model_copy(update={"meta": env.meta.model_copy(update=meta)})
    rule = {
        "rule_id": "sec06.blocked",
        "handler_id": "deny_tool",
        "resource_kind": "tool",
        "resource_id": "blocked",
        "action": "deny",
    }
    env.policy_rules = PolicyRulesProfile(inline_rules=[rule])
    return env


@pytest.mark.parametrize(
    ("execution_mode", "application_profile"),
    [(ExecutionMode.STRICT, None), (None, ApplicationProfile.PRODUCT)],
    ids=["strict", "product"],
)
def test_fail_closed_root_refuses_unattested_policy_plugin_before_import(
    published_module: str,
    execution_mode: ExecutionMode | None,
    application_profile: ApplicationProfile | None,
) -> None:
    env = _environment(execution_mode=execution_mode, application_profile=application_profile)

    with pytest.raises(SecurityConfigurationError) as refused:
        wire_policy_bundle(env)

    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert published_module not in sys.modules


def test_lab_root_still_loads_unattested_policy_plugin(published_module: str) -> None:
    wire_policy_bundle(_environment(execution_mode=None, application_profile=None))

    assert published_module in sys.modules
