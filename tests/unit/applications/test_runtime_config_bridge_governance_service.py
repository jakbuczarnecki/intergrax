# © Artur Czarnecki. All rights reserved.

"""T-IGX-102-A: governance_service pass-through on the shared runtime-context bridge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from intergrax.applications._shared import runtime_config_bridge as bridge
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
    PromptProfile,
)
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionConfiguration,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyOverloadMode,
    DependencyConcurrencyPolicy,
    DependencyConcurrencyPolicyBinding,
)
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    build_agent_runtime_governance_boundary,
    default_lab_capability_grants,
)
from testing_support.builder import (
    FakeLLMAdapter,
    build_in_memory_session_manager,
    build_runtime_request_for_tests,
)

from lab_application.host.settings import LabApplicationSettings
from lab_application.manifest import build_lab_manifest

pytestmark = [pytest.mark.unit, pytest.mark.no_ci]


def _request() -> RuntimeRequest:
    return build_runtime_request_for_tests(
        seed="t-igx-102a-bridge",
        tenant_id="tenant-102a",
        agent_id="echo",
        user_id="user-102a",
        session_id="session-102a",
        message="governance service pass-through probe",
    )


def _wiring() -> tuple[Any, ApplicationEnvironmentProfile]:
    settings = LabApplicationSettings.from_env()
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="t-igx-102a")
    env.prompt_profile = PromptProfile(catalog_path=Path("prompts"))
    wiring = wire_application_environment(build_lab_manifest(settings), env, tenant_id="tenant-102a")
    return wiring, env


class _RecordingRuntimeContext:
    calls: list[dict[str, Any]] = []

    @classmethod
    def build(cls, **kwargs: Any) -> str:
        cls.calls.append(kwargs)
        return "built"


def test_governance_service_reaches_runtime_context_build_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _RecordingRuntimeContext.calls = []
    monkeypatch.setattr(bridge, "RuntimeContext", _RecordingRuntimeContext)
    wiring, env = _wiring()
    sentinel = object()
    result = bridge.build_runtime_context_from_environment(
        _request(),
        wiring.build_context,
        env,
        llm_adapter=FakeLLMAdapter(),
        composition=wiring.composition,
        governance_service=sentinel,  # type: ignore[arg-type]
    )
    assert result == "built"
    assert len(_RecordingRuntimeContext.calls) == 1
    assert _RecordingRuntimeContext.calls[0]["governance_service"] is sentinel


def test_omitted_governance_service_forwards_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _RecordingRuntimeContext.calls = []
    monkeypatch.setattr(bridge, "RuntimeContext", _RecordingRuntimeContext)
    wiring, env = _wiring()
    bridge.build_runtime_context_from_environment(
        _request(),
        wiring.build_context,
        env,
        llm_adapter=FakeLLMAdapter(),
        composition=wiring.composition,
    )
    assert _RecordingRuntimeContext.calls[0]["governance_service"] is None


class _DenyAllMseBoundary:
    """Inert stand-in; the governance check under test runs before any tool call."""

    def authorize(self, request: object, **kwargs: object) -> object:
        raise AssertionError("not reached")


def _production_config() -> RuntimeConfig:
    config = RuntimeConfig(
        llm_adapter=FakeLLMAdapter(),
        enable_rag=False,
        enable_websearch=False,
    )
    config.dependency_concurrency_admission = DependencyConcurrencyAdmissionConfiguration(
        bindings=(
            DependencyConcurrencyPolicyBinding(
                identity=DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value="probe-tool"),
                policy=DependencyConcurrencyPolicy(
                    max_concurrent_calls=1,
                    overload_mode=DependencyConcurrencyOverloadMode.REJECT,
                ),
            ),
        )
    )
    config.tenant_id = "tenant-102a"
    config.meaningful_side_effect_authorization = _DenyAllMseBoundary()
    config.production_mode = True
    config.agent_runtime_governance = build_agent_runtime_governance_boundary(
        capability_grants=default_lab_capability_grants("tenant-102a"),
    )
    return config


def test_runtime_context_build_production_without_service_still_raises() -> None:
    with pytest.raises(ValueError, match="GovernanceService is required"):
        RuntimeContext.build(
            config=_production_config(),
            session_manager=build_in_memory_session_manager(),
        )


def test_bridge_production_without_service_still_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bridge,
        "materialize_runtime_config",
        lambda *args, **kwargs: _production_config(),
    )
    wiring, env = _wiring()
    with pytest.raises(ValueError, match="GovernanceService is required"):
        bridge.build_runtime_context_from_environment(
            _request(),
            wiring.build_context,
            env,
            llm_adapter=FakeLLMAdapter(),
            composition=wiring.composition,
        )
