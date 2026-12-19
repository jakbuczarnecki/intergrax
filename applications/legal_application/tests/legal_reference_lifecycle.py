# © Artur Czarnecki. All rights reserved.

"""Deploy/activate the Legal reference revision for app-building tests."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from intergrax.applications._shared.package_wiring import package_gate_memory_admission_evidence
from intergrax.applications._shared.production_execution_continuation_store import (
    open_production_execution_continuation_state_store,
)
from intergrax.applications._shared.production_host_composition import (
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_platform_persistence import (
    ProductionPlatformPersistence,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    wire_governed_reference_production_launcher,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.registry_projection_input_bundle import (
    reference_admission_mutation_id,
)
from testing_support.composed_trust_admission_stub import with_admitting_trust_admission

from legal_application.host.reference_lifecycle_input import build_legal_reference_lifecycle_input
from legal_application.host.settings import LegalBackendSettings


@contextmanager
def activated_legal_composition(
    settings: LegalBackendSettings,
    state_dir: Path,
    *,
    platform_persistence: ProductionPlatformPersistence | None = None,
) -> Iterator[tuple[ProductionProcessComposition, MaterializedRegistryProjection]]:
    """One process composition with the Legal reference revision deployed and serving."""
    store = open_production_execution_continuation_state_store(
        state_dir / "legal-continuation.state",
        missing_file_policy="empty",
    )
    try:
        composition = with_admitting_trust_admission(
            create_reference_production_process_composition(
                execution_continuation_state_store=store,
                memory_admission_evidence=package_gate_memory_admission_evidence(),
                platform_persistence=platform_persistence,
            )
        )
        projection_input, activation_request = build_legal_reference_lifecycle_input(
            settings,
            memory_admission_evidence=composition.memory_admission_evidence,
        )
        environment = projection_input.manifest.environment
        launcher, governance = wire_governed_reference_production_launcher(composition, environment)
        prepare_reference_runtime_materialization(
            composition.agent_platform_runtime.stores,
            projection_input,
            artifact_locator=activation_request.artifact_locator,
        )
        launcher.deploy_and_activate(
            projection_input,
            activation_request,
            principal=governance.principal,
            admission_mutation_id=reference_admission_mutation_id(
                projection_input.runtime_revision.runtime_revision_id
            ),
        )
        yield (
            composition,
            bootstrap_production_registry_projection(
                application_id=projection_input.manifest.app_id,
                application_environment_id=environment.profile_id,
                stores=composition.agent_platform_runtime.stores,
            ),
        )
    finally:
        store.close()
