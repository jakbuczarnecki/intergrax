# © Artur Czarnecki. All rights reserved.

"""LKW qualifier agent factories resolve their LLM under the host tenant authority."""

from __future__ import annotations

import pytest
from intergrax.applications.contracts.build_context import ApplicationBuildContext

from local_workspace_application.host.agent_factories import (
    build_local_workspace_model_routing_qualifier_from_context,
    build_local_workspace_tool_selection_qualifier_from_context,
)
from local_workspace_application.host.environment_profile import (
    build_local_workspace_environment_profile,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST
from local_workspace_application.tests.lkw_test_composition import (  # noqa: F401
    lkw_strict_host,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("lkw_strict_host")]


@pytest.mark.parametrize(
    ("factory", "contract_id"),
    [
        (build_local_workspace_tool_selection_qualifier_from_context, "tool_selection_qualifier"),
        (build_local_workspace_model_routing_qualifier_from_context, "model_routing_qualifier"),
    ],
)
def test_qualifier_factory_builds_on_strict_product_host(factory, contract_id: str) -> None:
    settings = LocalWorkspaceBackendSettings.from_env()
    ctx = ApplicationBuildContext(
        manifest=LOCAL_WORKSPACE_APPLICATION_MANIFEST,
        settings=settings,
        environment=build_local_workspace_environment_profile(settings),
    )
    binding = next(agent for agent in LOCAL_WORKSPACE_APPLICATION_MANIFEST.agents if agent.contract_id == contract_id)

    assert factory(ctx, binding) is not None
