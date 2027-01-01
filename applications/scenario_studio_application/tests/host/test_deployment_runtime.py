# © Artur Czarnecki. All rights reserved.

"""SFP-S11-02 over the real platform runtime: the admitted version and its rollback target both run."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from agents.scenario_factory.deployment import ComposedScenario
from agents.scenario_factory.tests.deployment.support import DEPLOYMENT, PERSON, World
from agents.scenario_factory.tests.persistence.support import SCENARIO, SCOPE, Platform, open_scenario
from intergrax.applications._shared.scenario_runtime_baseline import (
    ScenarioExecutionRequest,
    ScenarioRuntimeComposition,
    execute_scenario_task,
)
from intergrax.applications._shared.scenario_runtime_profiles import ScenarioRuntimeMode
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.runtime.registry.agent_registry import AgentRegistry
from intergrax.runtime.task.task import TaskState
from testing_support.builder import MeteringFakeLLMAdapter

from agents.echo.echo_agent import EchoAgent
from scenario_studio_application.host.deployment_runtime import LoadedScenario, PlatformScenarioRuntimeBuilder

pytestmark = pytest.mark.unit


class Loader:
    def __init__(self) -> None:
        self.loaded: list[str] = []

    def load(self, root: Path) -> LoadedScenario:
        described = json.loads((root / "scenario.json").read_text("utf-8"))
        self.loaded.append(described["version"])
        registry = AgentRegistry()
        registry.register(EchoAgent())
        manifest = ApplicationManifest.lab(
            app_id=described["app_id"],
            name=f"Echo {described['version']}",
            route_prefix="/v1/echoscenario",
            env_prefix="ECHO_SCENARIO_",
            agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
        )
        environment = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"echo.{described['version']}")
        return LoadedScenario(manifest, registry, environment)


@pytest.fixture(autouse=True)
def _host_of_the_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fake model, and the secret a production-attached runtime asks its host for (a test value)."""
    monkeypatch.setenv("INTERGRAX_DIAGNOSTIC_PROBLEM_LIST_CURSOR_SECRET", "deployment-test-cursor-secret-0123456789")
    adapter = MeteringFakeLLMAdapter()

    def resolve(env: object, agent_override: object | None = None, **_: object) -> object:
        return agent_override or adapter

    for name in ("resolve_llm_adapter", "resolve_optional_llm_adapter"):
        monkeypatch.setattr(f"intergrax.applications._shared.llm_resolver.{name}", resolve)


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    platform = Platform("sqlite", tmp_path)
    backend = platform.open()
    open_scenario(backend.records)
    yield World(tmp_path, backend, builder=PlatformScenarioRuntimeBuilder(Loader()))
    platform.close()


async def run(composed: ComposedScenario) -> TaskState:
    runtime = composed.runtime
    assert isinstance(runtime, ScenarioRuntimeComposition)
    try:
        assert runtime.runtime_mode is ScenarioRuntimeMode.PRODUCTION_ATTACHED
        request = ScenarioExecutionRequest(tenant_id=SCOPE.tenant_id, message="hello", capability="echo.basic")
        result = await execute_scenario_task(runtime, request)
        return result.task_result.state
    finally:
        runtime.close()


async def test_the_admitted_version_runs_and_so_does_its_rollback_target(world: World) -> None:
    _, composed = world.service.deploy(SCOPE, world.order(), deployed_by=PERSON)
    assert await run(composed) is TaskState.COMPLETED

    previous = world.service.compose_rollback(SCOPE, SCENARIO, DEPLOYMENT)

    assert previous.package == world.old
    assert await run(previous) is TaskState.COMPLETED
    assert isinstance(world.builder, PlatformScenarioRuntimeBuilder)
    assert isinstance(world.builder.loader, Loader)
    assert world.builder.loader.loaded == ["1.1.0", "1.0.0"]
