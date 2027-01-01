# © Artur Czarnecki. All rights reserved.

"""The evaluator is not the author of the scenario; where the authors are unknown, nobody is accepted."""

from __future__ import annotations

from ..blueprint.authorship import blueprint_contributors
from ..catalog.loading import load_ref
from ..catalog.service import ScenarioCatalog
from ..contracts import ScenarioBlueprint
from ..deployment.contracts import DeploymentRecord
from ..persistence import SfxArtifactStore, SfxPersistenceError, SfxScope
from .contracts import EvaluatorIdentity, ProductionIndicatorPlan
from .errors import MonitoringRefused


def _authors(records: SfxArtifactStore, scope: SfxScope, deployment: DeploymentRecord) -> frozenset[str]:
    unknown = MonitoringRefused(
        "sfx.monitoring.authors_unknown",
        f"who wrote {deployment.package.package_id} {deployment.package.package_version} cannot be read; "
        "restore its catalog entry, blueprint and specification",
    )
    try:
        for entry in ScenarioCatalog(records).entries(scope, include_retired=True):
            package = (entry.package_id, entry.package_version, entry.package_checksum)
            if package == (
                deployment.package.package_id,
                deployment.package.package_version,
                deployment.package.package_checksum,
            ):
                blueprint = load_ref(records, scope, deployment.scenario_id, entry.blueprint_ref, ScenarioBlueprint)
                return frozenset(item.principal_id for item in blueprint_contributors(records, scope, blueprint))
    except (SfxPersistenceError, ValueError) as error:
        raise unknown from error
    raise unknown


def require_independent(
    records: SfxArtifactStore,
    scope: SfxScope,
    deployment: DeploymentRecord,
    plan: ProductionIndicatorPlan,
    evaluator: EvaluatorIdentity,
) -> None:
    if evaluator.principal.principal_id in _authors(records, scope, deployment):
        raise MonitoringRefused(
            "sfx.monitoring.evaluator_is_author",
            f"{evaluator.principal.principal_id} wrote the scenario; name another evaluator",
        )
    if evaluator.model is None:
        return
    if not plan.authoring_models:
        raise MonitoringRefused(
            "sfx.monitoring.authors_unknown",
            "the plan names no authoring model and instruction; declare them or name a person as evaluator",
        )
    if evaluator.model in plan.authoring_models:
        raise MonitoringRefused(
            "sfx.monitoring.evaluator_is_author",
            f"model {evaluator.model.model_id} wrote the scenario under this instruction; name another evaluator",
        )
