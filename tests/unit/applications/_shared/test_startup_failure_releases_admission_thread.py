"""A failed host construction or startup releases the dependency admission thread (T-IGX-320-A)."""

from __future__ import annotations

import importlib
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared import harness_host_runtime, scenario_runtime_baseline
from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications._shared.workspace_cleanup_wiring import (
    apply_factory_lifespans,
    build_factory_lifespans,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.runtime.execution import execution_bound_catalog_tool_composition
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    materialize_tool_dependency_attempt_boundary,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.tools.registry.runtime import ToolRegistry
from intergrax.utils.attribute_access import optional as optional_attr
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def _close_leaked_boundaries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A leak must fail its test, not keep the pytest process alive afterwards."""
    created: list[DependencyAttemptExecutionBoundary] = []
    original_init = DependencyAttemptExecutionBoundary.__init__

    def _recording_init(self: DependencyAttemptExecutionBoundary, *args: object, **kwargs: object) -> None:
        original_init(self, *args, **kwargs)
        created.append(self)

    monkeypatch.setattr(DependencyAttemptExecutionBoundary, "__init__", _recording_init)
    yield
    for boundary in created:
        boundary.close()


def _admission_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "dependency-admission-boundary"}


def _boundary_backed_invoker(*_args: object, **_kwargs: object) -> SimpleNamespace:
    boundary = materialize_tool_dependency_attempt_boundary(
        tool_dependency_concurrency_admission_configuration("t-igx-320-tool"),
        production_mode=False,
    )
    assert boundary is not None
    return SimpleNamespace(tool_invoker=SimpleNamespace(close=boundary.close))


def _refuse(*_args: object, **_kwargs: object) -> object:
    raise RuntimeError("startup refused")


def _lab_runtime() -> harness_host_runtime.HarnessHostRuntime:
    manifest = ApplicationManifest.lab(
        app_id="t_igx_320",
        name="T-IGX-320",
        route_prefix="/v1/t_igx_320",
        env_prefix="T_IGX_320_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="t_igx_320.lab")
    return harness_host_runtime.build_harness_host_runtime(manifest, environment, use_in_memory_trace=True)


@pytest.fixture
def _stub_host_invoker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        harness_host_runtime,
        "build_declarative_invoker_for_application_host",
        _boundary_backed_invoker,
    )


@pytest.mark.usefixtures("_stub_host_invoker")
def test_factory_failure_after_the_runtime_releases_the_admission_thread() -> None:
    @releases_resources_on_startup_failure
    def _inner_factory() -> harness_host_runtime.HarnessHostRuntime:
        return _lab_runtime()

    @releases_resources_on_startup_failure
    def _outer_factory() -> None:
        _inner_factory()
        raise RuntimeError("startup refused")

    before = _admission_threads()

    with pytest.raises(RuntimeError, match="startup refused"):
        _outer_factory()

    assert _admission_threads() == before


@pytest.mark.usefixtures("_stub_host_invoker")
def test_successful_factory_keeps_the_runtime_until_it_is_closed() -> None:
    before = _admission_threads()

    runtime = releases_resources_on_startup_failure(_lab_runtime)()

    assert len(_admission_threads() - before) == 1
    runtime.close()
    assert _admission_threads() == before


@pytest.mark.usefixtures("_stub_host_invoker")
@pytest.mark.parametrize(
    ("module_name", "factory_name"),
    [
        ("attestation_demo.host.factory", "create_attestation_demo_application"),
        ("intergrax_assistant_application.host.factory", "create_intergrax_assistant_application"),
        ("poc_template_application.host.factory", "create_poc_template_application"),
    ],
)
def test_application_factory_failure_releases_the_admission_thread(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    factory_name: str,
) -> None:
    module = importlib.import_module(module_name)
    monkeypatch.setattr(module, "bootstrap_harness_host_platform", _refuse)
    before = _admission_threads()

    with pytest.raises(RuntimeError, match="startup refused"):
        optional_attr(module, factory_name)()

    assert _admission_threads() == before


def test_every_application_factory_that_builds_a_harness_runtime_releases_it() -> None:
    factories = sorted((_REPOSITORY_ROOT / "applications").glob("*/host/factory.py"))
    unguarded = [
        path.parent.parent.name
        for path in factories
        if (
            "build_harness_host_runtime(" in (text := path.read_text(encoding="utf-8"))
            or "build_local_workspace_harness_host_runtime(" in text
        )
        and "@releases_resources_on_startup_failure\ndef create_" not in text
    ]

    assert factories
    assert unguarded == []


@pytest.mark.usefixtures("_stub_host_invoker")
def test_scheduler_startup_failure_releases_the_admission_thread() -> None:
    class _RefusingScheduler:
        async def start(self) -> None:
            raise RuntimeError("startup refused")

        async def stop(self) -> None:
            return None

    before = _admission_threads()
    runtime = _lab_runtime()
    app = FastAPI()
    apply_factory_lifespans(app, runtime, schedulers=[_RefusingScheduler()])

    with pytest.raises(RuntimeError, match="startup refused"), TestClient(app):
        pass

    assert _admission_threads() == before


def _mcp_coupled_host(runtime: harness_host_runtime.HarnessHostRuntime, inner: FastAPI) -> FastAPI:
    fastmcp = pytest.importorskip("fastmcp")
    fastapi_mcp = importlib.import_module("intergrax.applications._shared.fastapi_mcp")
    return fastapi_mcp.couple_harness_host_fastapi_with_mcp(
        inner,
        fastmcp.FastMCP("t-igx-320"),
        runtime=runtime,
        extra_lifespans=build_factory_lifespans(runtime),
    )


@pytest.mark.usefixtures("_stub_host_invoker")
def test_mcp_host_inner_startup_failure_releases_the_admission_thread() -> None:
    before = _admission_threads()
    inner = FastAPI()
    inner.router.on_startup.append(_refuse)
    app = _mcp_coupled_host(_lab_runtime(), inner)

    with pytest.raises(RuntimeError, match="startup refused"), TestClient(app):
        pass

    assert _admission_threads() == before


@pytest.mark.usefixtures("_stub_host_invoker")
def test_mcp_host_closes_the_runtime_after_the_inner_app_has_stopped() -> None:
    before = _admission_threads()
    alive_at_inner_shutdown: list[int] = []
    inner = FastAPI()
    inner.router.on_shutdown.append(lambda: alive_at_inner_shutdown.append(len(_admission_threads() - before)))
    app = _mcp_coupled_host(_lab_runtime(), inner)

    with TestClient(app):
        pass

    assert alive_at_inner_shutdown == [1]
    assert _admission_threads() == before


def test_plugin_shutdown_runs_every_callback_after_one_raises() -> None:
    before = _admission_threads()
    owned = _boundary_backed_invoker()
    app = FastAPI()
    attach_plugin_shutdown(app, [_refuse, owned.tool_invoker.close])

    with pytest.raises(RuntimeError, match="startup refused"), TestClient(app):
        pass

    assert _admission_threads() == before


def test_execution_bound_refusal_after_the_invoker_releases_the_admission_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution_bound_catalog_tool_composition, "wire_suspended_execution_operation_store", _refuse)
    before = _admission_threads()

    with pytest.raises(RuntimeError, match="startup refused"):
        execution_bound_catalog_tool_composition.build_execution_bound_catalog_tool_composition(
            registry=ToolRegistry(),
            policy_bundle=MagicMock(),
            caller_agent_id="t-igx-320",
            sandbox_availability=MagicMock(),
            production_mode=False,
            scope_policy=MagicMock(),
            agent_runtime_governance=None,
            canonical_inner_execution_guard=None,
            meaningful_side_effect_authorization=None,
            document_store=None,
            continuation_dependencies=None,
            reentry_claim_owner_id="t-igx-320",
            dependency_concurrency_admission=tool_dependency_concurrency_admission_configuration(
                "t-igx-320-tool",
            ),
        )

    assert _admission_threads() == before


def test_scenario_runtime_refusal_after_the_invoker_releases_the_admission_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        scenario_runtime_baseline,
        "build_declarative_invoker_for_application_host",
        _boundary_backed_invoker,
    )
    monkeypatch.setattr(scenario_runtime_baseline, "build_application_host_orchestration_wiring", _refuse)
    before = _admission_threads()

    with pytest.raises(RuntimeError, match="startup refused"):
        scenario_runtime_baseline.build_scenario_runtime_from_environment(
            environment=ApplicationEnvironmentProfile.lab_defaults(profile_id="t_igx_320.scenario"),
            registry=scenario_runtime_baseline.build_scenario_lab_agent_registry(
                scenario_runtime_baseline.ScenarioLabAgentRegistration(agent=EchoAgent()),
            ),
            tenant_id="t1",
        )

    assert _admission_threads() == before
