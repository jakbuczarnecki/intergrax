# © Artur Czarnecki. All rights reserved.

"""Door of production monitoring: a person declares the limits of a deployed version (SFP-S13-01 over S11-04).

The evaluation stays internal: the platform runs it against its own indicator and sample sources.
Plans, evaluations and alerts are read with ``sfx.read_version``.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from ..contracts import Identifier
from ..contracts.base import ArrayOf, NonEmptyArrayOf
from ..monitoring.contracts import DeclaredIndicator, ModelInstruction, SamplingPlan
from ..monitoring.plan import PlanOrder, declare_plan
from . import commands as c
from .layer import SfxResult
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import Operation, actor_of, command_operation, human_approver, record_result, scope_of


class DeclareIndicatorPlanCommand(c.ScenarioCommand):
    work_item_id: Identifier
    deployment_id: Identifier
    indicators: NonEmptyArrayOf[DeclaredIndicator]
    detect_within_seconds: Annotated[int, Field(ge=1)]
    sampling: SamplingPlan
    #: Every model and instruction that took part in writing the scenario.
    authoring_models: ArrayOf[ModelInstruction] = ()


def _declare(ports: SfxPorts, command: DeclareIndicatorPlanCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    human_approver(context, scope.tenant_id)
    order = PlanOrder(
        scenario_id=command.scenario_id,
        work_item_id=command.work_item_id,
        deployment_id=command.deployment_id,
        indicators=command.indicators,
        detect_within_seconds=command.detect_within_seconds,
        sampling=command.sampling,
        authoring_models=command.authoring_models,
    )
    records = bound(ports.records, "records")
    plan = declare_plan(records, scope, order, actor=actor_of(context), at=ports.clock())
    return record_result("sfx.declare_indicator_plan", plan)


MONITORING_OPERATIONS: tuple[Operation, ...] = (
    command_operation("sfx.declare_indicator_plan", "L2", DeclareIndicatorPlanCommand, _declare),
)
