# © Artur Czarnecki. All rights reserved.

"""Declaring the limits of a deployed version; only a laboratory deployment can be monitored here."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pydantic import ValidationError

from ..contracts import PrincipalRef
from ..deployment.contracts import DeploymentRecord
from ..deployment.errors import DeploymentRefused
from ..deployment.service import read_deployment
from ..persistence import SfxArtifactStore, SfxScope, sfx_artifact_id
from ..persistence.scope import INDICATOR_PLAN_KIND
from .contracts import DeclaredIndicator, ModelInstruction, ProductionIndicatorPlan, SamplingPlan
from .errors import MonitoringRefused


@dataclass(frozen=True, slots=True)
class PlanOrder:
    scenario_id: str
    work_item_id: str
    deployment_id: str
    indicators: tuple[DeclaredIndicator, ...]
    detect_within_seconds: int
    sampling: SamplingPlan
    authoring_models: tuple[ModelInstruction, ...] = ()


def plan_artifact_id(scenario_id: str, deployment_id: str) -> str:
    return sfx_artifact_id(scenario_id, INDICATOR_PLAN_KIND, deployment_id)


def lab_deployment(
    records: SfxArtifactStore, scope: SfxScope, scenario_id: str, deployment_id: str
) -> DeploymentRecord:
    try:
        deployment = read_deployment(records, scope, scenario_id, deployment_id)
    except DeploymentRefused as error:
        raise MonitoringRefused("sfx.monitoring.no_deployment", str(error)) from error
    if deployment.environment_class != "LAB":
        raise MonitoringRefused(
            "sfx.monitoring.not_laboratory",
            f"deployment {deployment_id} is {deployment.environment_class}; only synthetic LAB runs are evaluated",
        )
    return deployment


def declare_plan(
    records: SfxArtifactStore, scope: SfxScope, order: PlanOrder, *, actor: PrincipalRef, at: datetime
) -> ProductionIndicatorPlan:
    deployment = lab_deployment(records, scope, order.scenario_id, order.deployment_id)
    artifact_id = plan_artifact_id(order.scenario_id, order.deployment_id)
    try:
        plan = ProductionIndicatorPlan.sealed(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            work_item_id=order.work_item_id,
            scenario_id=order.scenario_id,
            artifact_id=artifact_id,
            version=records.current_version_number(scope, artifact_id) + 1,
            created_at=at,
            created_by=actor,
            deployment_id=order.deployment_id,
            package=deployment.package,
            indicators=order.indicators,
            detect_within_seconds=order.detect_within_seconds,
            sampling=order.sampling,
            authoring_models=order.authoring_models,
        )
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "plan"
        raise MonitoringRefused("sfx.monitoring.invalid_plan", f"{where}: {first['msg']}") from error
    records.append_envelope(scope, plan)
    return plan
