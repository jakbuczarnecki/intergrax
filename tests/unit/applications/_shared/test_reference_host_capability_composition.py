# © Artur Czarnecki. All rights reserved.

"""The reference host composes a real trust admission, so the W-09 refusal is not triggered."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.deploy_activate_pipeline import RevisionTrustAdmissionNotComposedError
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
    create_reference_production_process_composition,
)
from intergrax.applications._shared.reference_host_capability_composition import (
    build_reference_host_application_composition,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    wire_governed_reference_production_launcher,
)
from intergrax.applications._shared.reference_runtime_materialization import (
    prepare_reference_runtime_materialization,
)
from intergrax.applications._shared.registry_projection_input_bundle import reference_admission_mutation_id
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile

from local_workspace_application.host.environment_profile import build_local_workspace_environment_profile
from local_workspace_application.host.reference_lifecycle_input import (
    build_local_workspace_reference_lifecycle_input,
)
from local_workspace_application.host.settings import LocalWorkspaceBackendSettings
from local_workspace_application.manifest import LOCAL_WORKSPACE_APPLICATION_MANIFEST

pytestmark = [pytest.mark.unit]


def _activate(composition: ProductionProcessComposition, env: ApplicationEnvironmentProfile) -> None:
    projection_input, activation_request = build_local_workspace_reference_lifecycle_input()
    launcher, governance = wire_governed_reference_production_launcher(composition, env)
    prepare_reference_runtime_materialization(
        composition.agent_platform_runtime.stores,
        projection_input,
        artifact_locator=activation_request.artifact_locator,
    )
    launcher.deploy_and_activate(
        projection_input,
        activation_request,
        principal=governance.principal,
        admission_mutation_id=reference_admission_mutation_id(projection_input.runtime_revision.runtime_revision_id),
    )


def test_host_composition_reaches_activation_and_a_bare_composition_is_still_refused() -> None:
    env = build_local_workspace_environment_profile(LocalWorkspaceBackendSettings.from_env())

    with pytest.raises(RevisionTrustAdmissionNotComposedError):
        _activate(create_reference_production_process_composition(), env)

    composed = create_reference_production_process_composition(
        application_composition=build_reference_host_application_composition(
            env,
            application_id=LOCAL_WORKSPACE_APPLICATION_MANIFEST.app_id,
        ),
    )
    assert composed.agent_capability_runtime is not None
    _activate(composed, env)
