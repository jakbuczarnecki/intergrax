# © Artur Czarnecki. All rights reserved.

"""SEC-06 (OD-PDC-SCOPE-07): execution authority and budget policy entry points require provenance.

The distributions are real and published on ``sys.path``; nothing on the import path is stubbed.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from intergrax.applications._shared.host_orchestration_backend_spec_builder import (
    build_host_orchestration_loop_init_spec_from_environment,
)
from intergrax.applications.contracts.application_host import ApplicationProfile
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.core.plugins.discovery import (
    EP_EXECUTION_AUTHORITY_POLICIES,
    EP_EXECUTION_BUDGET_ALLOCATION_POLICIES,
    reset_entry_point_spec_cache_for_tests,
)
from intergrax.core.security.security_configuration import (
    PLUGIN_TRUST_POLICY_MISSING,
    SecurityConfigurationError,
)
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.registry.agent_registry import AgentRegistry
from testing_support.builder import FakeLLMAdapter
from tests.support.entry_point_distribution import publish_entry_point_distribution

pytestmark = [pytest.mark.unit]

_PLUGIN_ID = "sec06"


@dataclass(frozen=True)
class _Group:
    group: str
    config_field: str
    spec_field: str
    method: str


_GROUPS = (
    _Group(
        group=EP_EXECUTION_AUTHORITY_POLICIES,
        config_field="execution_authority_policy_id",
        spec_field="authority_policy",
        method="resolve_child_authority",
    ),
    _Group(
        group=EP_EXECUTION_BUDGET_ALLOCATION_POLICIES,
        config_field="execution_budget_allocation_policy_id",
        spec_field="budget_allocation_policy",
        method="resolve_child_budget",
    ),
)


@pytest.fixture(params=_GROUPS, ids=("authority", "budget"))
def published(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[_Group, str]]:
    group: _Group = request.param
    module = f"sec06_policy_{uuid.uuid4().hex}"
    publish_entry_point_distribution(
        tmp_path,
        group=group.group,
        name=_PLUGIN_ID,
        module=module,
        source=f"class Plugin:\n    def {group.method}(self, context):\n        return None\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reset_entry_point_spec_cache_for_tests()
    yield group, module
    reset_entry_point_spec_cache_for_tests()
    sys.modules.pop(module, None)


def _environment(
    application_profile: ApplicationProfile, execution_mode: ExecutionMode
) -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="sec06.execution-policy")
    orchestration = env.orchestration_profile.model_copy(update={"max_parallel_nodes": 2, "max_inflight_nodes": 2})
    return env.model_copy(
        update={
            "application_profile": application_profile,
            "execution_mode": execution_mode,
            "orchestration_profile": orchestration,
        }
    )


@pytest.mark.parametrize(
    ("application_profile", "execution_mode"),
    [(ApplicationProfile.LAB, ExecutionMode.STRICT), (ApplicationProfile.PRODUCT, ExecutionMode.BALANCED)],
    ids=("strict", "product"),
)
def test_unattested_policy_is_refused_before_import(
    published: tuple[_Group, str], application_profile: ApplicationProfile, execution_mode: ExecutionMode
) -> None:
    group, module = published
    runtime_config = RuntimeConfig(llm_adapter=FakeLLMAdapter(), **{group.config_field: _PLUGIN_ID})

    with pytest.raises(SecurityConfigurationError) as refused:
        build_host_orchestration_loop_init_spec_from_environment(
            AgentRegistry(),
            env=_environment(application_profile, execution_mode),
            llm_adapter=FakeLLMAdapter(),
            runtime_config=runtime_config,
        )

    assert refused.value.reason_code == PLUGIN_TRUST_POLICY_MISSING
    assert module not in sys.modules


def test_lab_control_loads_the_policy(published: tuple[_Group, str]) -> None:
    group, module = published
    runtime_config = RuntimeConfig(
        llm_adapter=FakeLLMAdapter(),
        require_plugin_provenance=False,
        **{group.config_field: _PLUGIN_ID},
    )

    spec = build_host_orchestration_loop_init_spec_from_environment(
        AgentRegistry(),
        env=_environment(ApplicationProfile.LAB, ExecutionMode.BALANCED),
        llm_adapter=FakeLLMAdapter(),
        runtime_config=runtime_config,
    )

    assert module in sys.modules
    policies = {"authority_policy": spec.authority_policy, "budget_allocation_policy": spec.budget_allocation_policy}
    assert type(policies[group.spec_field]).__module__ == module
