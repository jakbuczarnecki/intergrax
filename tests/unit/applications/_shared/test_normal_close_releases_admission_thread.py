"""Normal close of a successful composition releases the dependency admission thread (T-IGX-374-A)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared import scenario_runtime_baseline
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.runtime.execution import execution_bound_catalog_tool_composition
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.tools.providers.hitl.bundle import HITL_TOOL_IDS
from intergrax.tools.registry.runtime import ToolRegistry
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

from echo.echo_agent import EchoAgent

pytestmark = pytest.mark.unit

_TOOL_ID = HITL_TOOL_IDS[0]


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


def _admission_environment() -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="t_igx_374.scenario")
    return env.model_copy(
        update={
            "reliability_profile": env.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(_TOOL_ID),
                },
            ),
        },
    )


def test_scenario_runtime_close_releases_the_admission_thread() -> None:
    before = _admission_threads()
    composition = scenario_runtime_baseline.build_scenario_runtime_from_environment(
        environment=_admission_environment(),
        registry=scenario_runtime_baseline.build_scenario_lab_agent_registry(
            scenario_runtime_baseline.ScenarioLabAgentRegistration(agent=EchoAgent()),
        ),
        tenant_id="t1",
    )
    assert _admission_threads() - before

    composition.close()
    composition.close()

    assert _admission_threads() == before


def test_execution_bound_composition_close_releases_the_admission_thread() -> None:
    before = _admission_threads()
    composition = execution_bound_catalog_tool_composition.build_execution_bound_catalog_tool_composition(
        registry=ToolRegistry(),
        policy_bundle=MagicMock(),
        caller_agent_id="t-igx-374",
        sandbox_availability=MagicMock(),
        production_mode=False,
        scope_policy=MagicMock(),
        agent_runtime_governance=None,
        canonical_inner_execution_guard=None,
        meaningful_side_effect_authorization=None,
        document_store=None,
        continuation_dependencies=None,
        reentry_claim_owner_id="t-igx-374",
        dependency_concurrency_admission=tool_dependency_concurrency_admission_configuration(_TOOL_ID),
    )
    assert _admission_threads() - before

    composition.close()
    composition.close()

    assert _admission_threads() == before
