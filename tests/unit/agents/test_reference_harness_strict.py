# © Artur Czarnecki. All rights reserved.

"""Regression: Tier-2 reference_harness strict mode after application-boundary refactor."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import NoReturn

import pytest
from intergrax.agents.reference_harness import (
    LabHarnessContext,
)
from intergrax.applications._shared.lab_harness_context import (
    lab_harness_context_from_build_context,
)
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    build_dependency_concurrency_admission_for_tool_ids,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionConfiguration,
)
from intergrax.runtime.modality.modality_profile import lab_default_modality_profile
from intergrax.runtime.nexus.agents.reference_harness_runtime import (
    build_lab_agent_runtime_config,
    build_lab_agent_runtime_context,
    lab_harness_context_from_modality_tooling,
)
from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
from intergrax.runtime.nexus.tools.runtime_tool_invoker_composition import (
    ProductionRuntimeToolInvokerCompositionError,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    ToolDependencyAttemptBoundaryMaterializationError,
)
from intergrax.runtime.tools.scope_policy import StaticToolScopePolicy
from intergrax.runtime.wiring.harness_governance import LabAllowGovernanceService
from testing_support.builder import FakeLLMAdapter, build_runtime_request_for_tests

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def _request() -> RuntimeRequest:
    return build_runtime_request_for_tests(
        seed="strict-probe",
        tenant_id="tenant-strict",
        agent_id="echo",
        user_id="user-strict",
        session_id="session-strict",
        message="strict probe",
    )


class _UnusedSideEffectAuthorization:
    """Declared port for context assembly; no tool effect runs here, so any call is a failure."""

    def authorize(self, request: object, **_: object) -> NoReturn:
        raise AssertionError("side-effect authorization must not run during context assembly")


def _admission_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "dependency-admission-boundary"}


@pytest.mark.parametrize(
    ("with_authorization", "with_trace_db", "error"),
    [
        (False, True, ProductionRuntimeToolInvokerCompositionError),
        (True, False, ValueError),
    ],
)
def test_failed_strict_context_build_releases_admission_thread(
    tmp_path: Path,
    with_authorization: bool,
    with_trace_db: bool,
    error: type[Exception],
) -> None:
    harness = LabHarnessContext(
        policy_bundle=RuntimePolicyBundle(),
        strict_harness=True,
        trace_db_path=tmp_path / "strict_trace" if with_trace_db else None,
        dependency_concurrency_admission=_admission(),
        meaningful_side_effect_authorization=(_UnusedSideEffectAuthorization() if with_authorization else None),
    )
    before = _admission_threads()
    with pytest.raises(error):
        build_lab_agent_runtime_context(
            request=_request(),
            llm_adapter=FakeLLMAdapter(),
            harness=harness,
        )
    assert _admission_threads() == before


def test_strict_harness_without_side_effect_authorization_fails_closed(tmp_path: Path) -> None:
    harness = LabHarnessContext(
        policy_bundle=RuntimePolicyBundle(),
        strict_harness=True,
        trace_db_path=tmp_path / "strict_trace",
        dependency_concurrency_admission=_admission(),
    )
    with pytest.raises(ProductionRuntimeToolInvokerCompositionError):
        build_lab_agent_runtime_context(
            request=_request(),
            llm_adapter=FakeLLMAdapter(),
            harness=harness,
        )


def _admission() -> DependencyConcurrencyAdmissionConfiguration:
    return build_dependency_concurrency_admission_for_tool_ids(("websearch.query",))


def test_strict_harness_without_tool_admission_fails_closed(tmp_path: Path) -> None:
    harness = LabHarnessContext(
        policy_bundle=RuntimePolicyBundle(),
        strict_harness=True,
        trace_db_path=tmp_path / "strict_trace",
    )
    with pytest.raises(ToolDependencyAttemptBoundaryMaterializationError):
        build_lab_agent_runtime_context(
            request=_request(),
            llm_adapter=FakeLLMAdapter(),
            harness=harness,
        )


def test_build_context_harness_carries_profile_tool_admission() -> None:
    environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="strict-admission")
    environment.reliability_profile.dependency_concurrency_admission = _admission()
    build_context = ApplicationBuildContext.for_manifest(
        ApplicationManifest.lab(app_id="lab", name="Lab", agents=[]),
        environment=environment,
        strict_harness=True,
    )
    harness = lab_harness_context_from_build_context(build_context)
    assert harness.dependency_concurrency_admission == _admission()


def test_strict_harness_builds_production_context_with_governance(tmp_path: Path) -> None:
    trace_path = tmp_path / "strict_trace"
    harness = LabHarnessContext(
        policy_bundle=RuntimePolicyBundle(),
        strict_harness=True,
        trace_db_path=trace_path,
        dependency_concurrency_admission=_admission(),
        meaningful_side_effect_authorization=_UnusedSideEffectAuthorization(),
    )
    ctx = build_lab_agent_runtime_context(
        request=_request(),
        llm_adapter=FakeLLMAdapter(),
        harness=harness,
    )
    try:
        assert ctx.config.production_mode is True
        assert ctx.config.trace_db_path == str(trace_path)
        assert isinstance(ctx.governance_service, LabAllowGovernanceService)
    finally:
        ctx.close()


def test_strict_harness_without_trace_db_raises_on_context_build() -> None:
    harness = LabHarnessContext(
        policy_bundle=RuntimePolicyBundle(),
        strict_harness=True,
        trace_db_path=None,
        dependency_concurrency_admission=_admission(),
        meaningful_side_effect_authorization=_UnusedSideEffectAuthorization(),
    )
    with pytest.raises(ValueError, match="trace_db_path must be set"):
        build_lab_agent_runtime_context(
            request=_request(),
            llm_adapter=FakeLLMAdapter(),
            harness=harness,
        )


def test_strict_harness_preserves_policy_bundle_and_tool_scope(tmp_path: Path) -> None:
    scope = StaticToolScopePolicy(allowed_tools={"websearch.query"})
    bundle = RuntimePolicyBundle(tool_access=scope)
    harness = LabHarnessContext(
        policy_bundle=bundle,
        strict_harness=True,
        trace_db_path=tmp_path / "strict_trace",
    )
    config = build_lab_agent_runtime_config(
        request=_request(),
        llm_adapter=FakeLLMAdapter(),
        harness=harness,
    )
    assert config.policy_bundle is bundle
    assert config.tool_scope_policy is scope


def test_lab_harness_context_from_modality_tooling_defaults_modality_when_strict() -> None:
    ctx = lab_harness_context_from_modality_tooling(
        policy_bundle=RuntimePolicyBundle(),
        strict_harness=True,
    )
    assert ctx.modality_profile == lab_default_modality_profile()
