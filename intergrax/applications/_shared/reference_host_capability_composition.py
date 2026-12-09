# © Artur Czarnecki. All rights reserved.

"""Reference host capability composition: a real trust admission for product reference hosts (W-09).

The reference lifecycle launcher refuses activation when no capability runtime (and so no trust
admission) is composed. A product reference host installs no delegated packages, so it composes an
empty catalog and roster, but a real admin service whose ``assert_revision_trust_admissible`` runs the
lab package-trust sources. The host governance (mutation boundary, tenant authority) comes from the
same host profile as the lifecycle launcher.
"""

from __future__ import annotations

from intergrax.agent_distribution.agent_project_metadata import AgentProjectMetadata
from intergrax.agent_distribution.dependency import DependencyResolverInput
from intergrax.agent_distribution.materialization_service import RuntimeMaterializationService
from intergrax.agent_distribution.resolver import CallableDependencyResolver, ResolvedDependencyClosure
from intergrax.agent_distribution.task_capability_resolution import (
    DETERMINISTIC_MAPPING_RESOLVER_ID,
    TaskCapabilityResolutionNoMatch,
    TaskCapabilityResolutionRequest,
    TaskCapabilityResolutionResult,
    TaskCapabilityResolverId,
)
from intergrax.agent_distribution.trust import AgentInstallationTrustRecord
from intergrax.applications._shared.production_agent_capability_runtime import (
    AgentCapabilityApplicationComposition,
    ProductionAgentPlatformAdminConfig,
    lab_package_trust_composition,
)
from intergrax.applications._shared.production_delegated_subtask_plans import (
    ProductionDelegatedSubtaskPlanConfig,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    build_reference_production_control_plane_governance,
)
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile


class _NoCapabilityResolver:
    """A reference host maps no task kind to a delegated capability: every resolution is a no-match."""

    @property
    def resolver_id(self) -> TaskCapabilityResolverId:
        return DETERMINISTIC_MAPPING_RESOLVER_ID

    def resolve(self, request: TaskCapabilityResolutionRequest) -> TaskCapabilityResolutionResult:
        raise TaskCapabilityResolutionNoMatch(
            f"reference host maps no capability for task_kind={request.task_kind.value!r}",
        )


class _NoInstalledAgentMetadata:
    def get_metadata(self, metadata_ref: str) -> AgentProjectMetadata | None:
        del metadata_ref
        return None


class _NoDelegatedTrustRecords:
    def build_trust_record(self, *, package_digest: str, package_id: str) -> AgentInstallationTrustRecord:
        raise ValueError(f"reference host composes no delegated package trust ({package_id}@{package_digest})")


def _refuse_dependency_resolution(resolver_input: DependencyResolverInput) -> ResolvedDependencyClosure:
    del resolver_input
    raise ValueError("reference host composes no package installs; dependency resolution is not available")


def build_reference_host_application_composition(
    env: ApplicationEnvironmentProfile,
    *,
    application_id: str,
    release_id: str = "reference-release",
    tenant_id: str | None = None,
) -> AgentCapabilityApplicationComposition:
    """Compose the real trust admission of one product reference host (no installed packages)."""
    governance = build_reference_production_control_plane_governance(env, tenant_id=tenant_id)
    return AgentCapabilityApplicationComposition(
        capability_resolver=_NoCapabilityResolver(),
        catalog_providers=(),
        package_metadata_refs={},
        package_logical_agents={},
        trust_record_factory=_NoDelegatedTrustRecords(),
        admin_config=ProductionAgentPlatformAdminConfig(
            metadata_provider=_NoInstalledAgentMetadata(),
            materialization_service=RuntimeMaterializationService({}),
            dependency_resolver=CallableDependencyResolver(_refuse_dependency_resolution),
            mutation_authorization_boundary=governance.mutation_authorization_boundary,
            environment_tenant_resolver=governance.environment_tenant_resolver,
            package_trust=lab_package_trust_composition(),
        ),
        delegated_plan_config=ProductionDelegatedSubtaskPlanConfig(
            application_id=application_id,
            application_environment_id=env.profile_id,
            application_release_id=release_id,
            package_metadata_refs={},
            package_logical_agents={},
        ),
    )


__all__ = ["build_reference_host_application_composition"]
