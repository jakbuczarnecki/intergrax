"""ECS-S1-05: strict runtime composition, typed authority, exact dependency admission (V-PROD)."""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from applications.governed_contractor_application.tests.host.strict_serving_test_environment import (
    close_strict_serving_session,
    install_strict_serving_test_environment,
    strict_serving_settings,
)
from intergrax.applications._shared import harness_host_runtime as _hhr
from intergrax.applications._shared import roster_agent_contract_authority as _rca
from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
from intergrax.applications._shared.harness_registry_authority import (
    HarnessHostRegistryAuthorityError,
    RegistryAssemblyMode,
    resolve_harness_host_registry,
    resolve_registry_assembly_mode,
)
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    build_reference_host_tool_dependency_concurrency_admission,
    resolve_dependency_concurrency_admission_configuration,
)
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.contracts.agent_runtime_governance import CapabilityGrant
from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionRequest,
    DependencyConcurrencyIdentity,
    DependencyConcurrencyKind,
    DependencyConcurrencyPolicyMissingError,
    is_dependency_concurrency_admission_error,
)
from intergrax.contracts.execution_identity import (
    bind_active_execution_identity,
    mint_attempt_id,
    mint_execution_id,
    validate_run_id,
)
from intergrax.distributed.providers.sqlite_kv_store import SqliteDistributedKVStore
from intergrax.runtime.agent_governance.audit import GovernanceAuditRecorder, InMemoryGovernanceAuditSink
from intergrax.runtime.agent_governance.authorization_boundary import AgentRuntimeGovernanceBoundary
from intergrax.runtime.agent_governance.capability_resolver import InMemoryCapabilityGrantResolver
from intergrax.runtime.agent_governance.pipeline import AgentRuntimeGovernancePipeline
from intergrax.runtime.agent_governance.policy_engine import AgentRuntimePolicyEngine, AllowAllPolicyProvider
from intergrax.runtime.governance.active_execution_governance_identity import (
    ActiveExecutionGovernanceIdentity,
    bind_active_execution_governance_identity,
)
from intergrax.runtime.nexus.errors.error_codes import RuntimeErrorCode
from intergrax.runtime.nexus.errors.tool_scope_violation_error import ToolHostTenantViolationError
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    ToolDependencyAttemptBoundaryMaterializationError,
    materialize_tool_dependency_attempt_boundary,
)
from intergrax.runtime.task.active_task_registry import ActiveTaskRegistry
from intergrax.runtime.task.task import Task
from intergrax.skills.registry.tool_requirements import available_tool_ids_for_profile
from intergrax.tools.core.contracts import ToolContract, ToolRetryPolicy
from intergrax.tools.execution_models import ToolEffectCertainty, ToolExecutionRequest
from pydantic import BaseModel
from starlette.testclient import TestClient
from testing_support.builder import canonical_run_id_for_tests
from tests.unit.applications.governed_contractor.test_prod_q_r1_r7_d4_strict_production_gca_launcher import (
    _GCA_ENV,
    _gca_environment,
    _host_runtime_for_startup,
    _open_with_activation,
)
from tests.unit.runtime.nexus.tools.test_gr10_r9_orchestration_mse import _RecordingMseBoundary
from tests.unit.runtime.nexus.tools.test_harness_w4_r1_production_tool_admission_behavior import (
    _identity_scope,
    _reset_identity,
    _state,
)

from governed_contractor_application.host.collaborative_work_local_fixture import (
    build_in_memory_collaborative_work_repositories,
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
    settings: Any
    live_authorities: tuple[Any, ...]
    lab_authority_calls: list[Any]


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
    # Observe, without altering behaviour, which agent-contract authority the live strict host wires
    # and whether the LAB compatibility authority is ever materialized.
    wired_authorities: list[Any] = []
    lab_calls: list[Any] = []
    real_wire = _hhr.wire_application_environment
    real_lab = _rca.materialize_manifest_contract_authority_lab_compat

    def _spy_wire(*args: Any, **kwargs: Any) -> Any:
        wired_authorities.append(kwargs.get("agent_contract_authority"))
        return real_wire(*args, **kwargs)

    def _spy_lab(manifest: Any) -> Any:
        lab_calls.append(manifest)
        return real_lab(manifest)

    monkeypatch.setattr(_hhr, "wire_application_environment", _spy_wire)
    monkeypatch.setattr(_rca, "materialize_manifest_contract_authority_lab_compat", _spy_lab)
    session = _open_with_activation(tmp_path, environment=_gca_environment())
    try:
        app = create_governed_contractor_strict_production_asgi_app(
            session,
            settings=settings,
            host_runtime=_host_runtime_for_startup(settings, execution_tenant_id=_GCA_ENV),
        )
        with TestClient(app):
            yield _Live(
                harness=app.state.harness_runtime,
                session=session,
                settings=settings,
                live_authorities=tuple(wired_authorities),
                lab_authority_calls=lab_calls,
            )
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
    # Composition-time: the declared set is exactly what the tool profile derives.
    derived = build_reference_host_tool_dependency_concurrency_admission(tool_profile, max_concurrent_calls=1)
    assert derived is not None
    assert frozenset(b.identity for b in derived.bindings) == declared
    # The admitting boundary belongs to the same environment/application that the projection admitted.
    evidence = h.registry_projection_evidence
    assert evidence is not None
    assert h.environment.profile_id == env.profile_id == evidence.application_environment_id
    assert env.reliability_profile.dependency_concurrency_admission is not None


# --- TOOL dependency-concurrency admission on the real path -----------------------------------


class _ProbeIn(BaseModel):
    value: int = 1


class _ProbeOut(BaseModel):
    result: int = 1


class _ProbeHandler:
    def execute(self, request: Any) -> BaseModel:
        return _ProbeOut()


_UNDECLARED_TOOL = "ecs.s1_05.undeclared.tool"
_DECLARED_TOOL = "workspace.list_files"


def _host_tenant_state(run_id: str) -> Any:
    """A run of the tenant the live strict host is wired to."""
    state = _state(run_id)
    state.request = replace(state.request, tenant_id=_GCA_ENV)
    return state


def _tenant_governance(tenant_id: str, *capabilities: str) -> AgentRuntimeGovernanceBoundary:
    grant = CapabilityGrant(tenant_id=tenant_id, agent_id="agent-1", allowed_capabilities=frozenset(capabilities))
    pipeline = AgentRuntimeGovernancePipeline(
        capability_resolver=InMemoryCapabilityGrantResolver((grant,)),
        policy_engine=AgentRuntimePolicyEngine((AllowAllPolicyProvider(),)),
        audit_recorder=GovernanceAuditRecorder(InMemoryGovernanceAuditSink()),
    )
    return AgentRuntimeGovernanceBoundary(pipeline)


def _host_tenant_identity_scope(run_id: str) -> tuple[Any, Any]:
    exec_token = bind_active_execution_identity(
        run_id=validate_run_id(run_id), attempt_id=mint_attempt_id(), execution_id=mint_execution_id()
    )
    gov_token = bind_active_execution_governance_identity(
        ActiveExecutionGovernanceIdentity(
            tenant_id=_GCA_ENV, workspace_id="test-workspace", principal_id="principal-A"
        ),
    )
    return exec_token, gov_token


@pytest.fixture
def live_invoker(live: _Live, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The live host's RuntimeToolInvoker, driven through its public ``invoke``.

    Only the capability grant table is substituted for the test principal (the live host grants
    capabilities to its manifest agents only); registry, dependency boundary, inner guard,
    attempt authorization and task scope stay the live strict objects.
    """
    invoker = live.harness._owned_declarative_tool_invoker.tool_invoker
    monkeypatch.setattr(
        invoker,
        "_agent_runtime_governance",
        _tenant_governance(_GCA_ENV, "workspace", _UNDECLARED_TOOL),
    )
    invoker.registry.register(
        contract=ToolContract(
            tool_id=_UNDECLARED_TOOL,
            name="undeclared",
            description="registered but not declared in the dependency admission set",
            input_schema=_ProbeIn,
            output_schema=_ProbeOut,
            error_mapping={},
            side_effects=False,
            retry_policy=ToolRetryPolicy(max_attempts=1, backoff_ms=0),
        ),
        handler=_ProbeHandler(),
    )
    try:
        yield invoker
    finally:
        invoker.registry.unregister(_UNDECLARED_TOOL)


def _invoke(invoker: Any, tool_id: str, run_id: str, state: Any) -> Any:
    contract = invoker.registry.get(tool_id).contract
    return invoker.invoke(
        state=state,
        agent_id="agent-1",
        request=ToolExecutionRequest(
            run_id=validate_run_id(run_id),
            tool_id=tool_id,
            step_id="1",
            input=contract.input_schema(),
        ),
    )


def test_tool_admission_through_live_invoker_grants_saturates_and_rejects_undeclared(
    live: _Live, live_invoker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = live.harness
    boundary = _boundary(h)
    identity = DependencyConcurrencyIdentity(kind=DependencyConcurrencyKind.TOOL, value=_DECLARED_TOOL)
    assert identity in _declared(h)
    capacity = boundary._admission._entries[identity].policy.max_concurrent_calls

    run_id = str(canonical_run_id_for_tests("ecs-s1-05-admission"))
    state = _host_tenant_state(run_id)
    asyncio.run(
        ActiveTaskRegistry.register(
            Task(task_id=state.task_id, tenant_id=state.tenant_id, user_id="u", message="m", agent_id="agent-1"),
            validate_run_id(run_id),
        )
    )
    # Record what the invoker asks the real boundary for (the real acquire still runs).
    requests: list[DependencyConcurrencyAdmissionRequest] = []
    real_acquire = boundary.acquire

    def _recording_acquire(request: DependencyConcurrencyAdmissionRequest, **kwargs: Any) -> Any:
        requests.append(request)
        return real_acquire(request, **kwargs)

    monkeypatch.setattr(boundary, "acquire", _recording_acquire)
    exec_token, gov_token = _host_tenant_identity_scope(run_id)
    try:
        # 1) grant: the declared tool is admitted by the invoker; it reaches the physical executor
        #    (any failure there is not a dependency-admission refusal).
        granted = _invoke(live_invoker, _DECLARED_TOOL, run_id, state)
        assert [(r.dependency, r.tenant_id) for r in requests] == [(identity, state.tenant_id)]
        assert not (granted.error is not None and "DependencyConcurrency" in granted.error.error_message)

        # 2) saturation: hold the whole declared capacity, then the invoker refuses without a physical start.
        held = [real_acquire(requests[0]) for _ in range(capacity)]
        try:
            saturated = _invoke(live_invoker, _DECLARED_TOOL, run_id, state)
        finally:
            for handle in held:
                boundary.release_after_submit_failure(handle)
        assert saturated.success is False
        assert saturated.error is not None
        assert saturated.error.error_code == RuntimeErrorCode.DEPENDENCY_ERROR
        assert "DependencyConcurrencyExceededError" in saturated.error.error_message
        assert saturated.effect_certainty is ToolEffectCertainty.NOT_STARTED

        # 3) the slot is available again after release.
        again = _invoke(live_invoker, _DECLARED_TOOL, run_id, state)
        assert not (again.error is not None and "DependencyConcurrency" in again.error.error_message)

        # 4) a registered tool outside the declared set is rejected by admission, typed.
        with pytest.raises(DependencyConcurrencyPolicyMissingError) as exc:
            _invoke(live_invoker, _UNDECLARED_TOOL, run_id, state)
        assert is_dependency_concurrency_admission_error(exc.value)
    finally:
        _reset_identity(exec_token, gov_token)


def test_tool_invocation_of_another_tenant_is_refused_before_admission(
    live: _Live, live_invoker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    boundary = _boundary(live.harness)
    requests: list[DependencyConcurrencyAdmissionRequest] = []

    def _recording_acquire(request: DependencyConcurrencyAdmissionRequest, **kwargs: Any) -> Any:
        requests.append(request)
        raise AssertionError("admission must not be requested")

    monkeypatch.setattr(boundary, "acquire", _recording_acquire)
    run_id = str(canonical_run_id_for_tests("ecs-s1-05-foreign-tenant"))
    state = _state(run_id)
    assert state.tenant_id != _GCA_ENV
    asyncio.run(
        ActiveTaskRegistry.register(
            Task(task_id=state.task_id, tenant_id=state.tenant_id, user_id="u", message="m", agent_id="agent-1"),
            validate_run_id(run_id),
        )
    )
    # Identity and capability grant agree with the run's own tenant: only the host tenant check refuses.
    monkeypatch.setattr(live_invoker, "_agent_runtime_governance", _tenant_governance(state.tenant_id, "workspace"))
    exec_token, gov_token = _identity_scope(run_id)
    try:
        with pytest.raises(ToolHostTenantViolationError):
            _invoke(live_invoker, _DECLARED_TOOL, run_id, state)
    finally:
        _reset_identity(exec_token, gov_token)
    assert requests == []


# --- no LAB / default authority reachable in STRICT -------------------------------------------


def test_no_lab_authority_reachable_in_live_strict_host(live: _Live) -> None:
    h = live.harness
    assert h.environment.execution_mode is ExecutionMode.STRICT
    # The agent-contract authority actually wired into the live strict host is the revision-bound
    # roster authority, never the manifest/LAB compatibility authority.
    assert len(live.live_authorities) >= 1
    for authority in live.live_authorities:
        assert authority is not None
        assert isinstance(authority, _rca.RosterAgentContractAuthority)
        assert not isinstance(authority, _rca.ManifestAgentContractAuthority)
    # The LAB compatibility materializer was never invoked while composing the live host.
    assert live.lab_authority_calls == []
    # The registry was resolved by revision-bound projection authority only.
    assert h.registry_projection_evidence is not None


def _strict_build(live: _Live, tmp_path: Path, **overrides: Any) -> Any:
    manifest = build_governed_contractor_manifest()
    env = build_governed_contractor_environment_profile(live.settings)
    overrides.setdefault("collaborative_work_repositories", build_in_memory_collaborative_work_repositories())
    overrides.setdefault("meaningful_side_effect_authorization", _RecordingMseBoundary(allow=True))
    return build_harness_host_runtime(
        manifest,
        env,
        settings=live.settings,
        tenant_id=_GCA_ENV,
        trace_db_path=tmp_path / "trace.db",
        runtime_events_db_path=tmp_path / "events.db",
        key_value_cache=SqliteDistributedKVStore(tmp_path / "kv.db"),
        **overrides,
    )


def test_strict_host_build_without_contract_authority_is_refused_not_lab_fallback(live: _Live, tmp_path: Path) -> None:
    lab_before = len(live.lab_authority_calls)
    with pytest.raises(_rca.StrictAgentContractAuthorityError):
        _strict_build(live, tmp_path, registry_projection=None)
    assert len(live.lab_authority_calls) == lab_before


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


def test_strict_host_build_without_registry_projection_is_refused(live: _Live, tmp_path: Path) -> None:
    # Durable stores and the live strict contract authority are supplied, so the build reaches the
    # registry authority check; only the projection is missing.
    authority = live.live_authorities[0]
    with pytest.raises(HarnessHostRegistryAuthorityError, match="requires MaterializedRegistryProjection"):
        _strict_build(live, tmp_path, registry_projection=None, agent_contract_authority=authority)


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
