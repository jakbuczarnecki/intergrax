# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P4: the business agent deploy flag is read through the application-owned BusinessAgentDeployment."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.business_agent_certification import BUSINESS_AGENT_IDS
from intergrax.applications._shared.business_agent_deploy_wiring import resolve_business_agent_deploy_wiring
from intergrax.applications.contracts.business_agent_deployment import BusinessAgentDeployment
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.contracts.agent_contract_meta import AgentContract

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _env_with_flag(env: ApplicationEnvironmentProfile, *, enabled: bool | None) -> ApplicationEnvironmentProfile:
    declared = env.host_deployment_profile.model_dump()
    declared.pop("business_agents_deploy_enabled", None)
    if enabled is not None:
        declared["business_agents_deploy_enabled"] = enabled
    env.host_deployment_profile = type(env.host_deployment_profile).model_validate(declared)
    return env


def _product_env(*, enabled: bool | None) -> ApplicationEnvironmentProfile:
    return _env_with_flag(ApplicationEnvironmentProfile.product_defaults(), enabled=enabled)


def test_a_laboratory_host_never_deploys_business_agents() -> None:
    wiring = resolve_business_agent_deploy_wiring(
        _env_with_flag(ApplicationEnvironmentProfile.lab_defaults(), enabled=True), agent_factories=()
    )
    assert wiring.enabled is False
    assert wiring.report is None
    assert wiring.agent_ids == ()


@pytest.mark.parametrize("enabled", [None, False])
def test_an_absent_or_false_flag_means_disabled(enabled: bool | None) -> None:
    wiring = resolve_business_agent_deploy_wiring(_product_env(enabled=enabled), agent_factories=())
    assert wiring.enabled is False
    assert wiring.report is None
    assert wiring.agent_ids == ()


class _UnreadyAgent:
    """A business agent whose contract lacks the deploy requirements (no capability, no owner team)."""

    def get_contract(self) -> AgentContract:
        return AgentContract(id="unready", name="Unready", description="no deploy requirements", capabilities=[])


def test_an_enabled_flag_with_a_deploy_ready_report_enables_the_business_agents() -> None:
    env = _product_env(enabled=True)
    assert BusinessAgentDeployment.from_host_deployment(env.host_deployment_profile).business_agents_deploy_enabled
    wiring = resolve_business_agent_deploy_wiring(env, agent_factories=())
    assert wiring.report is not None and wiring.report.deploy_ready is True
    assert wiring.enabled is True
    assert wiring.agent_ids == BUSINESS_AGENT_IDS


def test_an_enabled_flag_with_an_agent_that_is_not_deploy_ready_stays_disabled() -> None:
    wiring = resolve_business_agent_deploy_wiring(_product_env(enabled=True), agent_factories=(_UnreadyAgent,))
    assert wiring.report is not None and wiring.report.deploy_ready is False
    assert wiring.enabled is False
    assert wiring.agent_ids == BUSINESS_AGENT_IDS
