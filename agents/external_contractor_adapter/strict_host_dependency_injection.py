# © Artur Czarnecki. All rights reserved.

"""Typed host dependency injection after authoritative AC3 factory materialization (R3-F01)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from intergrax.contracts.dependency_concurrency_admission import (
    DependencyConcurrencyAdmissionConfiguration,
    DependencyConcurrencyKind,
)
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.contracts.sanctioned_external_work_operation import (
    SanctionedExternalWorkOperationPort,
)
from intergrax.contracts.tier2_agent import Tier2Agent
from intergrax.integrations.contracts.external_work import ExternalWorkIntegration
from intergrax.runtime.execution.agent_runtime_context import RuntimeContext
from intergrax.runtime.execution.agent_runtime_io import RuntimeRequest
from intergrax.runtime.policy.meaningful_side_effect_authorization import (
    MeaningfulSideEffectAuthorizationBoundary,
)

from external_contractor_adapter.external_contractor_adapter_agent import (
    ExternalContractorAdapterAgent,
)


class StrictExternalWorkHostAgentInjectionError(TypeError):
    """Authoritative materialization cannot receive strict host injection."""


@dataclass(frozen=True, slots=True)
class StrictExternalWorkHostRuntimeAuthority:
    """Immutable host-qualified runtime authority (admission + policy pack identity)."""

    dependency_concurrency_admission: DependencyConcurrencyAdmissionConfiguration
    immutable_policy_bundle: ImmutableRuntimePolicyBundle


@dataclass(frozen=True, slots=True)
class StrictExternalWorkHostRuntimeMaterialization:
    """Instance-scoped host materialization inputs for strict Tier-2 runtime context."""

    authority: StrictExternalWorkHostRuntimeAuthority
    materialize_runtime_context: Callable[[RuntimeRequest, object | None], RuntimeContext]


def _require_tool_dependency_admission(
    configuration: DependencyConcurrencyAdmissionConfiguration | None,
) -> DependencyConcurrencyAdmissionConfiguration:
    if configuration is None:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host requires reliability_profile.dependency_concurrency_admission",
        )
    tool_bindings = tuple(
        binding for binding in configuration.bindings if binding.identity.kind is DependencyConcurrencyKind.TOOL
    )
    if not tool_bindings:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host requires TOOL dependency_concurrency_admission bindings",
        )
    return configuration


def _require_immutable_policy_bundle(
    bundle: ImmutableRuntimePolicyBundle | None,
) -> ImmutableRuntimePolicyBundle:
    if bundle is None:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host requires admitted ImmutableRuntimePolicyBundle",
        )
    if not str(bundle.bundle_id).strip() or not str(bundle.version).strip():
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host policy bundle requires bundle_id and version",
        )
    try:
        recomputed = bundle.with_canonical_digest()
    except ValueError as exc:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host policy bundle canonical_digest inconsistent with artifact",
        ) from exc
    if not recomputed.canonical_digest:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host policy bundle requires canonical_digest",
        )
    if bundle.canonical_digest and bundle.canonical_digest != recomputed.canonical_digest:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict host policy bundle canonical_digest inconsistent with artifact",
        )
    if not bundle.canonical_digest:
        bundle = recomputed
    return bundle


def validate_strict_external_work_host_runtime_authority(
    *,
    dependency_concurrency_admission: DependencyConcurrencyAdmissionConfiguration | None,
    immutable_policy_bundle: ImmutableRuntimePolicyBundle | None,
) -> StrictExternalWorkHostRuntimeAuthority:
    """Fail-closed validation for host-qualified strict runtime authority."""
    admission = _require_tool_dependency_admission(dependency_concurrency_admission)
    policy_bundle = _require_immutable_policy_bundle(immutable_policy_bundle)
    return StrictExternalWorkHostRuntimeAuthority(
        dependency_concurrency_admission=admission,
        immutable_policy_bundle=policy_bundle,
    )


def materialize_with_strict_external_work_host_dependencies(
    agent: Tier2Agent,
    *,
    external_work: ExternalWorkIntegration,
    authorization_boundary: MeaningfulSideEffectAuthorizationBoundary | None,
    sanctioned_operation_port: SanctionedExternalWorkOperationPort,
    require_sanctioned_external_work_mutations: bool,
    runtime_materialization: StrictExternalWorkHostRuntimeMaterialization | None = None,
) -> ExternalContractorAdapterAgent:
    """Apply frozen host ports to an artifact-authorized external contractor agent."""
    if not isinstance(agent, ExternalContractorAdapterAgent):
        raise StrictExternalWorkHostAgentInjectionError(
            "strict external work host injection requires ExternalContractorAdapterAgent "
            f"from authoritative factory; got {type(agent).__name__}",
        )
    if not require_sanctioned_external_work_mutations:
        raise StrictExternalWorkHostAgentInjectionError(
            "strict external work host injection requires require_sanctioned_external_work_mutations=True",
        )
    injected = agent.inject_sanctioned_external_work_host_dependencies(
        external_work=external_work,
        authorization_boundary=authorization_boundary,
        sanctioned_operation_port=sanctioned_operation_port,
        require_sanctioned_external_work_mutations=True,
    )
    if runtime_materialization is not None:
        return injected.inject_strict_external_work_host_runtime_materialization(
            runtime_materialization,
        )
    return injected


__all__ = [
    "StrictExternalWorkHostAgentInjectionError",
    "StrictExternalWorkHostRuntimeAuthority",
    "StrictExternalWorkHostRuntimeMaterialization",
    "materialize_with_strict_external_work_host_dependencies",
    "validate_strict_external_work_host_runtime_authority",
]
