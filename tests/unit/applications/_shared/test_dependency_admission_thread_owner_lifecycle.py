"""Every owner of a dependency admission boundary releases its non-daemon thread (T-IGX-262-A)."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from intergrax.applications._shared import declarative_tool_wiring
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.harness import lab_fastapi
from intergrax.runtime.execution import execution_bound_catalog_tool_composition
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

pytestmark = pytest.mark.unit


def _admission_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "dependency-admission-boundary"}


def _admission_environment() -> ApplicationEnvironmentProfile:
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="t-igx-262.admission")
    return env.model_copy(
        update={
            "reliability_profile": env.reliability_profile.model_copy(
                update={
                    "dependency_concurrency_admission": tool_dependency_concurrency_admission_configuration(
                        "t-igx-262-tool",
                    ),
                },
            ),
        },
    )


def _refuse_composition(*_args: object, **_kwargs: object) -> object:
    raise RuntimeError("composition refused")


def test_declarative_composition_failure_releases_the_admission_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(declarative_tool_wiring, "build_declarative_invoker_from_tool_wiring", _refuse_composition)
    tool_wiring = MagicMock()
    tool_wiring.profile.enabled = ("tool",)
    before = _admission_threads()

    with pytest.raises(RuntimeError, match="composition refused"):
        declarative_tool_wiring.build_declarative_invoker_for_application_host(
            tool_wiring,
            _admission_environment(),
            manifest=MagicMock(),
            agent_registry=MagicMock(),
            tenant_id="t1",
        )

    assert _admission_threads() == before


def test_execution_bound_composition_failure_releases_the_admission_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        execution_bound_catalog_tool_composition,
        "build_production_runtime_tool_invoker",
        _refuse_composition,
    )
    before = _admission_threads()
    required = dict.fromkeys(
        (
            "registry",
            "sandbox_availability",
            "agent_runtime_governance",
            "canonical_inner_execution_guard",
            "meaningful_side_effect_authorization",
            "scope_policy",
            "document_store",
            "continuation_dependencies",
            "policy_bundle",
            "caller_agent_id",
        ),
    )

    with pytest.raises(RuntimeError, match="composition refused"):
        execution_bound_catalog_tool_composition.build_execution_bound_catalog_tool_composition(
            **required,
            production_mode=False,
            reentry_claim_owner_id="t-igx-262",
            dependency_concurrency_admission=tool_dependency_concurrency_admission_configuration(
                "t-igx-262-tool",
            ),
        )

    assert _admission_threads() == before


def test_lazy_invoker_owner_builds_once_and_closes_its_invoker() -> None:
    invoker = MagicMock()
    factory = MagicMock(return_value=invoker)
    owner = declarative_tool_wiring.LazyDeclarativeCatalogToolInvokerOwner(factory)

    assert owner.get() is invoker
    assert owner.get() is invoker
    owner.close()

    factory.assert_called_once_with()
    invoker.tool_invoker.close.assert_called_once_with()
    with pytest.raises(RuntimeError, match="owner is closed"):
        owner.get()


def test_lab_app_shutdown_closes_the_harness_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    platform = MagicMock()
    platform.shutdown_callbacks = []
    monkeypatch.setattr(lab_fastapi, "bootstrap_harness_host_platform", lambda *_a, **_k: platform)
    monkeypatch.setattr(lab_fastapi, "wire_application_identity", lambda *_a, **_k: None)
    runtime = MagicMock()
    runtime.manifest.name = "lab"
    runtime.env_wiring.shadow_manager = None
    runtime.env_wiring.sandbox_manager = None
    app = lab_fastapi.create_lab_fastapi_from_runtime(runtime, route_prefix="/lab", mount_routes=False)

    with TestClient(app):
        runtime.close.assert_not_called()

    runtime.close.assert_called_once_with()
