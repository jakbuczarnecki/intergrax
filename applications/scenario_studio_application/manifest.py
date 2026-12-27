# © Artur Czarnecki. All rights reserved.

"""Declarative manifest of scenario_studio_application.

The platform harness runtime needs at least one roster agent, so the scaffold lab roster
(``echo``) is kept. The host mounts no agent route: its doors serve the Scenario Factory services.
"""

from __future__ import annotations

from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.integrations.registry.presets import lab_stack

from echo.echo_agent import EchoAgent


def build_scenario_studio_manifest() -> ApplicationManifest:
    return ApplicationManifest.lab(
        app_id="scenario_studio",
        name="Scenario Studio Lab Application",
        route_prefix="/v1/scenario_studio",
        env_prefix="SCENARIO_STUDIO_",
        integration_profile=lab_stack(),
        environment=ApplicationEnvironmentProfile.lab_defaults(profile_id="scenario_studio.lab"),
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        description="Scenario Factory doors (LAB)",
    )


APPLICATION_MANIFEST = build_scenario_studio_manifest()
