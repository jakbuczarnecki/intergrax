"""ECS-S1-05: strict runtime composition, typed authority, exact dependency admission (V-PROD)."""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.harness_registry_authority import (
    HarnessHostRegistryAuthorityError,
    RegistryAssemblyMode,
    resolve_harness_host_registry,
    resolve_registry_assembly_mode,
)
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    resolve_dependency_concurrency_admission_configuration,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.profile_resolution.errors import EffectiveProfileRevisionError
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyExceededError,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyPolicyMissingError,
    is_dependency_concurrency_admission_error,
)
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    ToolDependencyAttemptBoundaryMaterializationError,
    materialize_tool_dependency_attempt_boundary,
)
from intergrax.skills.registry.tool_requirements import available_tool_ids_for_profile
from starlette.testclient import TestClient
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)

from governed_contractor_application.host.environment_profile import (
    build_governed_contractor_environment_profile,
)
from governed_contractor_application.host.strict_production_serving import (
    create_governed_contractor_strict_production_asgi_app,
)
from governed_contractor_application.manifest import build_governed_contractor_manifest

pytestmark = [pytest.mark.integration]


@dataclass(frozen=True)
class _Live:
    harness: Any
    session: Any


@pytest.fixture(scope="module")
def live(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Live]:
    """One real strict GCA composition on a real, activated registry projection."""
    from applications.governed_contractor_application.tests.host.test_gr6_wire_production_decision_governance import (
        _test_policy_bundle,
    )

    tmp_path = tmp_path_factory.mktemp("ecs_s1_05")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("INTERGRAX_CRITICAL_ACTION_SIGNING_KEY", "tv-ecs-s1-05-" + secrets.token_urlsafe(32))
    install_strict_serving_test_environment(monkeypatch, tmp_path)
    settings = strict_serving_settings(
        tmp_path, execution_tenant_id=_GCA_ENV, runtime_policy_bundle=_test_policy_bundle()
    )
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
        )
        with TestClient(app):
            yield _Live(harness=app.state.harness_runtime, session=session)
    finally:
        close_strict_serving_session(session)
        monkeypatch.undo()


def _boundary(harness: Any) -> Any:
    return harness._owned_declarative_tool_invoker.tool_invoker._dependency_attempt_boundary


def _declared(harness: Any) -> frozenset[DependencyConcurrencyIdentity]:
    env = harness.env_wiring.build_context.environment
    cfg = env.reliability_profile.dependency_concurrency_admission
    assert cfg is not None
    return frozenset(b.identity for b in cfg.bindings)


# --- composition with production_mode=True on the real registry projection ---------------------


def test_strict_composition_runs_on_real_registry_projection(live: _Live) -> None:
    h = live.harness
    env = h.env_wiring.build_context.environment
    assert env.execution_mode is ExecutionMode.STRICT
    assert h.environment.execution_mode is ExecutionMode.STRICT
    evidence = h.registry_projection_evidence
    assert evidence is not None, "strict host must be revision-bound (projection evidence present)"
    assert evidence.application_id == h.manifest.app_id
    assert evidence.application_environment_id == env.profile_id


# --- admitted environment + dependency set equals exactly the declared set --------------------


def test_admitted_dependency_set_equals_declared_set(live: _Live) -> None:
    h = live.harness
    declared = _declared(h)
    admitted = frozenset(_boundary(h)._admission._entries)
    assert declared, "declared set must not be empty in STRICT"
    assert admitted == declared
    assert {i.kind for i in admitted} == {DependencyConcurrencyKind.TOOL}
    env = h.env_wiring.build_context.environment
    tool_profile = env.capabilities.tools
    assert {i.value for i in admitted} == set(available_tool_ids_for_profile(tool_profile))


# --- TOOL dependency-concurrency admission on the real path -----------------------------------


def test_tool_admission_on_real_boundary_grants_saturates_and_rejects_undeclared(live: _Live) -> None:
    h = live.harness
    boundary = _boundary(h)
    identity = sorted(_declared(h), key=lambda i: i.value)[0]
    entry = boundary._admission._entries[identity]
    capacity = entry.policy.max_concurrent_calls
    request = DependencyConcurrencyAdmissionRequest(dependency=identity, tenant_id=_GCA_ENV)
    handles = []
    try:
        for _ in range(capacity):
            handles.append(boundary.acquire(request))
        with pytest.raises(DependencyConcurrencyExceededError) as exc:
            boundary.acquire(request)
        assert is_dependency_concurrency_admission_error(exc.value)
    finally:
        for handle in handles:
            boundary.release_after_submit_failure(handle)
    # slot is available again after release
    again = boundary.acquire(request)
    boundary.release_after_submit_failure(again)

    undeclared = DependencyConcurrencyAdmissionRequest(
        dependency=DependencyConcurrencyIdentity(
            kind=DependencyConcurrencyKind.TOOL, value="ecs.s1_05.undeclared.tool"
        ),
        tenant_id=_GCA_ENV,
    )
    with pytest.raises(DependencyConcurrencyPolicyMissingError):
        boundary.acquire(undeclared)


# --- no LAB / default authority reachable in STRICT -------------------------------------------


def test_no_lab_authority_reachable_in_live_strict_host(live: _Live) -> None:
    h = live.harness
    assert h.registry_projection_evidence is not None
    assert _boundary(h) is not None, "strict host must own a real dependency boundary"
    authority = h.env_wiring.composition
    assert "lab" not in type(authority).__name__.lower()


def test_strict_refuses_manifest_development_registry_mode() -> None:
    env = build_governed_contractor_environment_profile(_settings())
    assert env.execution_mode is ExecutionMode.STRICT
    with pytest.raises(HarnessHostRegistryAuthorityError):
        resolve_registry_assembly_mode(env, explicit=RegistryAssemblyMode.MANIFEST_DEVELOPMENT)
    assert resolve_registry_assembly_mode(env) is RegistryAssemblyMode.REVISION_BOUND


def _settings() -> Any:
    from governed_contractor_application.host.settings import GovernedContractorBackendSettings

    return GovernedContractorBackendSettings.from_env()


def test_revision_bound_refuses_every_lab_fallback() -> None:
    manifest = build_governed_contractor_manifest()
    env = build_governed_contractor_environment_profile(_settings())
    from intergrax.applications.contracts.build_context import ApplicationBuildContext

    ctx = ApplicationBuildContext.for_manifest(manifest)
    common: dict[str, Any] = {
        "manifest": manifest,
        "build_context": ctx,
        "environment": env,
        "assembly_mode": RegistryAssemblyMode.REVISION_BOUND,
    }
    with pytest.raises(HarnessHostRegistryAuthorityError, match="requires MaterializedRegistryProjection"):
        resolve_harness_host_registry(**common)
    with pytest.raises(HarnessHostRegistryAuthorityError, match="requires MaterializedRegistryProjection"):
        resolve_harness_host_registry(registry=object(), **common)  # type: ignore[arg-type]
    with pytest.raises(HarnessHostRegistryAuthorityError, match="requires MaterializedRegistryProjection"):
        resolve_harness_host_registry(builders={}, **common)


# --- run without strict composition refused -----------------------------------------------------


def test_strict_host_build_without_registry_projection_is_refused(tmp_path: Path) -> None:
    manifest = build_governed_contractor_manifest()
    env = build_governed_contractor_environment_profile(_settings())
    # No strict composition inputs (no projection, no durable stores): no runtime is produced and
    # the refusal is a typed strict-authority error, never a silent LAB fallback.
    with pytest.raises((HarnessHostRegistryAuthorityError, EffectiveProfileRevisionError)):
        build_harness_host_runtime(
            manifest,
            env,
            tenant_id=_GCA_ENV,
            use_in_memory_trace=True,
            registry_projection=None,
        )


def test_development_assembly_refuses_projection_authority() -> None:
    manifest = build_governed_contractor_manifest()
    env = build_governed_contractor_environment_profile(_settings())
    from intergrax.applications.contracts.build_context import ApplicationBuildContext

    with pytest.raises(HarnessHostRegistryAuthorityError, match="forbidden for manifest development"):
        resolve_harness_host_registry(
            manifest=manifest,
            build_context=ApplicationBuildContext.for_manifest(manifest),
            environment=env,
            assembly_mode=RegistryAssemblyMode.MANIFEST_DEVELOPMENT,
            registry_projection=object(),  # type: ignore[arg-type]
        )


# --- absent / mismatched dependency fail closed with a typed error ---------------------------


def test_absent_dependency_admission_fails_closed_typed() -> None:
    resolved = resolve_dependency_concurrency_admission_configuration(None, production_mode=True)
    with pytest.raises(ToolDependencyAttemptBoundaryMaterializationError):
        materialize_tool_dependency_attempt_boundary(resolved, production_mode=True)


def test_mismatched_dependency_kind_set_fails_closed_typed() -> None:
    from intergrax.contracts.dependency_concurrency_admission import (
        DependencyConcurrencyAdmissionConfiguration,
        DependencyConcurrencyOverloadMode,
        DependencyConcurrencyPolicy,
        DependencyConcurrencyPolicyBinding,
    )

    non_tool = DependencyConcurrencyAdmissionConfiguration(
        bindings=(
            DependencyConcurrencyPolicyBinding(
                identity=DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.LLM_PROVIDER, value="p"),
                policy=DependencyConcurrencyPolicy(
                    max_concurrent_calls=1, overload_mode=DependencyConcurrencyOverloadMode.REJECT
                ),
            ),
        )
    )
    with pytest.raises(ToolDependencyAttemptBoundaryMaterializationError):
        materialize_tool_dependency_attempt_boundary(non_tool, production_mode=True)
