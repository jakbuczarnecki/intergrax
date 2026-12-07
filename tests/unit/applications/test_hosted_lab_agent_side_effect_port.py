# © Artur Czarnecki. All rights reserved.

"""Hosted strict lab agents get the host side-effect authorization port explicitly (T-IGX-201-A)."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.lab_harness_context import (
    lab_harness_context_from_build_context,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _Port:
    def authorize(self, request, *, source_agent_id: str = "", source_step_id: str | None = None):
        raise NotImplementedError("composition test only")


def _manifest() -> ApplicationManifest:
    return ApplicationManifest.lab(
        app_id="mse_port",
        name="MSE Port",
        route_prefix="/v1/mse_port",
        env_prefix="MSE_PORT_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )


def test_strict_lab_harness_has_no_default_side_effect_port() -> None:
    build_ctx = ApplicationBuildContext.for_manifest(_manifest(), strict_harness=True)

    harness = lab_harness_context_from_build_context(build_ctx)

    assert harness.meaningful_side_effect_authorization is None


def test_host_passes_its_side_effect_port_to_agent_builders() -> None:
    port = _Port()
    seen: list[object] = []

    def compose_builders(composition):
        harness = lab_harness_context_from_build_context(
            composition.factory_context,
            meaningful_side_effect_authorization=composition.meaningful_side_effect_authorization,
        )
        seen.append(harness.meaningful_side_effect_authorization)
        return {}

    build_harness_host_runtime(
        _manifest(),
        ApplicationEnvironmentProfile.lab_defaults(profile_id="mse_port.lab"),
        compose_builders=compose_builders,
        meaningful_side_effect_authorization=port,
        use_in_memory_trace=True,
    )

    assert seen == [port]
