# © Artur Czarnecki. All rights reserved.

"""Tier-3 wiring for ACP declarative catalog tool invoker."""

from __future__ import annotations

import threading
from collections.abc import Callable

from intergrax.applications._shared.agent_runtime_governance_wiring import (
    AgentRuntimeGovernanceMaterializationError,
    capability_grants_from_application_manifest,
)
from intergrax.applications._shared.strict_host_dependency_concurrency_admission import (
    resolve_dependency_concurrency_admission_configuration,
)
from intergrax.applications._shared.tool_life_declarative_tool_invoker_wiring import (
    resolve_external_operation_state_store_for_tool_invoker,
)
from intergrax.applications._shared.tool_life_execution_recovery_wiring import (
    ApplicationToolLifeExecutionRecoveryWiring,
)
from intergrax.applications._shared.tool_wiring import ApplicationToolWiring
from intergrax.applications._shared.wiring_posture import wiring_fails_closed
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.contracts.agent_runtime_governance import GovernanceAuditSinkPort
from intergrax.contracts.canonical_inner_governance import CanonicalInnerExecutionGuardPort
from intergrax.contracts.idempotency_store import IdempotencyStore
from intergrax.contracts.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationPort,
)
from intergrax.runtime.agent_governance.ports import AgentRuntimeGovernancePort
from intergrax.runtime.execution.application_declarative_tool_composition import (
    CatalogDeclarativeToolInvoker,
    build_production_runtime_tool_invoker,
)
from intergrax.runtime.policy.policy_bundle import RuntimePolicyBundle
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.resilience.dependency_attempt_boundary_composition import (
    materialize_tool_dependency_attempt_boundary,
)
from intergrax.runtime.resilience.dependency_attempt_execution_boundary import (
    DependencyAttemptExecutionBoundary,
)
from intergrax.runtime.sandbox.isolation_gate import sandbox_availability_provider
from intergrax.runtime.tools.idempotency_pre_effect_coordinator import (
    IdempotencyPreEffectCoordinator,
)
from intergrax.runtime.wiring.agent_runtime_governance_factory import (
    build_agent_runtime_governance_boundary,
)
from intergrax.tools.registry import ToolProfile


def declarative_catalog_tools_enabled(profile: ToolProfile) -> bool:
    """True when host tool profile enables catalog declarative tools."""
    return bool(profile.enabled or profile.enabled_bundles)


def build_declarative_invoker_from_tool_wiring(
    tool_wiring: ApplicationToolWiring,
    *,
    idempotency_store: IdempotencyStore | None = None,
    agent_runtime_governance: AgentRuntimeGovernancePort | None = None,
    canonical_inner_execution_guard: CanonicalInnerExecutionGuardPort | None = None,
    meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None,
    dependency_attempt_boundary: DependencyAttemptExecutionBoundary | None = None,
    tool_life_execution_recovery: ApplicationToolLifeExecutionRecoveryWiring | None = None,
    production_mode: bool = False,
    policy_bundle: RuntimePolicyBundle | None = None,
) -> CatalogDeclarativeToolInvoker | None:
    """Materialize catalog invoker when host tool profile enables catalog tools."""
    if not declarative_catalog_tools_enabled(tool_wiring.profile):
        return None
    if production_mode and agent_runtime_governance is None:
        raise AgentRuntimeGovernanceMaterializationError(
            "production declarative tool invoker requires agent_runtime_governance",
        )
    coordinator = (
        IdempotencyPreEffectCoordinator(idempotency_store=idempotency_store) if idempotency_store is not None else None
    )
    external_operation_store = resolve_external_operation_state_store_for_tool_invoker(
        tool_life_execution_recovery,
    )
    invoker = build_production_runtime_tool_invoker(
        registry=tool_wiring.registry,
        pre_effect_coordinator=coordinator,
        idempotency_store=idempotency_store,
        sandbox_availability=sandbox_availability_provider(tool_wiring.wiring_context),
        agent_runtime_governance=agent_runtime_governance,
        inner_execution_guard=canonical_inner_execution_guard,
        meaningful_side_effect_authorization=meaningful_side_effect_authorization,
        dependency_attempt_boundary=dependency_attempt_boundary,
        external_operation_store=external_operation_store,
        production_mode=production_mode,
    )
    # Fail closed: the declarative gate allows a side-effecting tool no rule matches, so the bundle is carried
    # only when the side-effect authorization port (a further refusal) is composed; else not_configured stays.
    return CatalogDeclarativeToolInvoker(
        tool_invoker=invoker,
        production_mode=production_mode,
        policy_bundle=policy_bundle if meaningful_side_effect_authorization is not None else None,
    )


def build_declarative_invoker_for_application_host(
    tool_wiring: ApplicationToolWiring,
    environment: ApplicationEnvironmentProfile,
    *,
    manifest: ApplicationManifest,
    agent_registry: AgentRegistryRead,
    tenant_id: str,
    rostered_agent_ids: frozenset[str] | None = None,
    idempotency_store: IdempotencyStore | None = None,
    canonical_inner_execution_guard: CanonicalInnerExecutionGuardPort | None = None,
    meaningful_side_effect_authorization: MeaningfulSideEffectAuthorizationPort | None = None,
    tool_life_execution_recovery: ApplicationToolLifeExecutionRecoveryWiring | None = None,
    policy_bundle: RuntimePolicyBundle | None = None,
    audit_sink: GovernanceAuditSinkPort | None = None,
) -> CatalogDeclarativeToolInvoker | None:
    """Compose declarative invoker with strict-mode agent governance (U5 / EP-14).

    ``audit_sink`` receives the governance decisions of a fail-closed posture; without it they stay in
    process memory. A posture without agent governance records none.
    """
    if not declarative_catalog_tools_enabled(tool_wiring.profile):
        return None
    production_mode = environment.execution_mode.value == "strict"
    governance: AgentRuntimeGovernancePort | None = None
    # A product profile is fail-closed like STRICT for tool authorization (AFS-W7-05): the per-agent capability
    # grants are built for either posture, while ``production_mode`` (budget, admission, MSE) stays STRICT-only.
    if wiring_fails_closed(environment):
        grants = capability_grants_from_application_manifest(
            manifest,
            tenant_id=tenant_id,
            agent_registry=agent_registry,
            rostered_agent_ids=rostered_agent_ids,
        )
        governance = build_agent_runtime_governance_boundary(capability_grants=grants, audit_sink=audit_sink)
    admission_configuration = resolve_dependency_concurrency_admission_configuration(
        environment.reliability_profile.dependency_concurrency_admission,
        production_mode=production_mode,
    )
    dependency_boundary = materialize_tool_dependency_attempt_boundary(
        admission_configuration,
        production_mode=production_mode,
    )
    try:
        return build_declarative_invoker_from_tool_wiring(
            tool_wiring,
            idempotency_store=idempotency_store,
            agent_runtime_governance=governance,
            canonical_inner_execution_guard=canonical_inner_execution_guard,
            meaningful_side_effect_authorization=meaningful_side_effect_authorization,
            dependency_attempt_boundary=dependency_boundary,
            tool_life_execution_recovery=tool_life_execution_recovery,
            production_mode=production_mode,
            policy_bundle=policy_bundle,
        )
    except BaseException:
        # No invoker exists to own the boundary, so its non-daemon thread is released here.
        if dependency_boundary is not None:
            dependency_boundary.begin_shutdown()
            dependency_boundary.drain_and_close()
        raise


class LazyDeclarativeCatalogToolInvokerOwner:
    """Builds one declarative invoker on first use and closes it with its host."""

    def __init__(self, factory: Callable[[], CatalogDeclarativeToolInvoker | None]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._invoker: CatalogDeclarativeToolInvoker | None = None
        self._closed = False

    def get(self) -> CatalogDeclarativeToolInvoker | None:
        with self._lock:
            if self._closed:
                raise RuntimeError("declarative tool invoker owner is closed")
            if self._invoker is None:
                self._invoker = self._factory()
            return self._invoker

    def close(self) -> None:
        with self._lock:
            self._closed = True
            close_declarative_catalog_tool_invoker(self._invoker)


def close_declarative_catalog_tool_invoker(
    invoker: CatalogDeclarativeToolInvoker | None,
) -> None:
    """Shut down host-owned catalog declarative ``RuntimeToolInvoker`` admission."""
    if invoker is None:
        return
    invoker.tool_invoker.close()
