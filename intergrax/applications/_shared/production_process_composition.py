# © Artur Czarnecki. All rights reserved.

"""Reference production V1 process-level composition root (AGENT-CONSOLIDATION-3-ARCH).

``ProductionProcessComposition`` is the canonical owner of one
``ProductionAgentPlatformRuntime`` and one ``ProductionAgentCapabilityRuntime``
per production process. AP lifecycle (prepare / project / activate) and
application host serving MUST receive the same ``agent_platform_runtime.stores``
bundle from this root.

Application ``main.py`` modules and product factories are consumers or wiring
glue — they are **not** lifecycle-store owners.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from intergrax.applications._shared.production_agent_platform_runtime import (
    ProductionAgentPlatformRuntime,
    build_production_agent_platform_runtime,
)
from intergrax.contracts.governed_external_work_host_store_bundle import (
    GovernedExternalWorkHostStoreBundlePort,
)

if TYPE_CHECKING:
    from intergrax.agent_distribution.sqlite_stores import SqliteAgentDistributionStoreBundle
    from intergrax.applications._shared.production_agent_capability_runtime import (
        AgentCapabilityApplicationComposition,
        ProductionAgentCapabilityRuntime,
    )
    from intergrax.applications._shared.production_platform_persistence import (
        ProductionPlatformPersistence,
    )
    from intergrax.applications._shared.serving_runtime_handoff import ServingRuntimeHandoff
    from intergrax.contracts.execution_continuation_state_store import (
        ExecutionContinuationStateStore,
    )
    from intergrax.contracts.provider_invocation_store import ProviderInvocationStore
    from intergrax.memory.contracts.provider_admission_evidence import (
        MemoryProviderAdmissionEvidenceContext,
    )
    from intergrax.runtime.execution.host_runtime_config import RuntimeConfig


@dataclass(frozen=True, slots=True)
class ProductionProcessComposition:
    """Process-level composition root for reference single-process production V1."""

    agent_platform_runtime: ProductionAgentPlatformRuntime
    agent_capability_runtime: ProductionAgentCapabilityRuntime | None = None
    provider_invocation_store: ProviderInvocationStore | None = None
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None
    governed_external_work_host_store_bundle: GovernedExternalWorkHostStoreBundlePort | None = None
    serving_runtime_handoff: ServingRuntimeHandoff | None = None
    # Platform-owned admission evidence; None keeps STRICT/PRODUCT admission fail-closed.
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None


def assemble_durable_production_process_composition(
    *,
    agent_platform_runtime: ProductionAgentPlatformRuntime,
    application_composition: AgentCapabilityApplicationComposition | None = None,
    provider_invocation_store: ProviderInvocationStore | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None,
    durable_store_bundle: SqliteAgentDistributionStoreBundle | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> ProductionProcessComposition:
    """Bind durable platform runtime and optional capability wiring (production opener only)."""
    capability_runtime = None
    if application_composition is not None:
        from intergrax.applications._shared.production_agent_capability_runtime import (
            build_production_agent_capability_runtime,
        )

        capability_runtime = build_production_agent_capability_runtime(
            runtime_config=runtime_config,
            agent_platform_runtime=agent_platform_runtime,
            application_composition=application_composition,
            durable_store_bundle=durable_store_bundle,
        )
    return ProductionProcessComposition(
        agent_platform_runtime=agent_platform_runtime,
        agent_capability_runtime=capability_runtime,
        provider_invocation_store=provider_invocation_store,
        execution_continuation_state_store=execution_continuation_state_store,
        memory_admission_evidence=memory_admission_evidence,
    )


def create_reference_production_process_composition(
    *,
    application_composition: AgentCapabilityApplicationComposition | None = None,
    provider_invocation_store: ProviderInvocationStore | None = None,
    execution_continuation_state_store: ExecutionContinuationStateStore | None = None,
    memory_admission_evidence: MemoryProviderAdmissionEvidenceContext | None = None,
    platform_persistence: ProductionPlatformPersistence | None = None,
    runtime_config: RuntimeConfig | None = None,
) -> ProductionProcessComposition:
    """Create one reference production process composition.

    ``platform_persistence`` binds durable shared platform stores; without it they are process-local.
    """
    agent_platform_runtime = build_production_agent_platform_runtime(platform_persistence=platform_persistence)
    capability_runtime = None
    if application_composition is not None:
        from intergrax.applications._shared.production_agent_capability_runtime import (
            build_production_agent_capability_runtime,
        )

        capability_runtime = build_production_agent_capability_runtime(
            runtime_config=runtime_config,
            agent_platform_runtime=agent_platform_runtime,
            application_composition=application_composition,
        )
    return ProductionProcessComposition(
        agent_platform_runtime=agent_platform_runtime,
        agent_capability_runtime=capability_runtime,
        provider_invocation_store=provider_invocation_store,
        execution_continuation_state_store=execution_continuation_state_store,
        memory_admission_evidence=memory_admission_evidence,
    )


__all__ = [
    "ProductionProcessComposition",
    "assemble_durable_production_process_composition",
    "create_reference_production_process_composition",
]
