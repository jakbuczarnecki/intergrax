# © Artur Czarnecki. All rights reserved.

"""Plan versions and the launch gate.

A plan is approved through ``ScenarioApprovalService`` with ``MEASUREMENT_PLAN_APPROVAL``; the
approval covers one exact digest. A change is a new version with a reason and needs its own
approval, so an earlier approval never launches a changed plan. Every version stays stored.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from pydantic import ValidationError

from ..contracts import ApprovalKind, ArtifactVersionRef, PrincipalRef, ScenarioApprovalRef, SfxArtifactRecord
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import MEASUREMENT_PLAN_KIND, SfxScope, sfx_artifact_id
from .contracts import MeasurementPlan, PlanTerms
from .errors import MeasurementRefused

PLAN_APPROVAL_KIND: ApprovalKind = "MEASUREMENT_PLAN_APPROVAL"


class PlanApprovalCheck(Protocol):
    """Satisfied by ``ScenarioApprovalService``."""

    def require_valid(
        self,
        approval: ScenarioApprovalRef,
        artifact: SfxArtifactRecord,
        *,
        approval_kind: ApprovalKind,
        contributors: tuple[PrincipalRef, ...],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class PlanVersionView:
    """One version as a report shows it; ``approval`` is ``None`` when none of those given covers it."""

    plan: MeasurementPlan
    approval: ScenarioApprovalRef | None


def plan_artifact_id(scenario_id: str) -> str:
    return sfx_artifact_id(scenario_id, MEASUREMENT_PLAN_KIND)


def current_plan(records: SfxArtifactStore, scope: SfxScope, scenario_id: str) -> MeasurementPlan:
    plan = records.current(scope, plan_artifact_id(scenario_id), MeasurementPlan)
    if plan is None:
        raise MeasurementRefused(
            "sfx.measurement.plan_missing", f"scenario {scenario_id} has no measurement plan; state one first"
        )
    return plan


class MeasurementPlanService:
    def __init__(self, *, records: SfxArtifactStore, clock: Callable[[], datetime]) -> None:
        self._records = records
        self._clock = clock

    def propose(
        self, scope: SfxScope, *, work_item_id: str, scenario_id: str, terms: PlanTerms, created_by: PrincipalRef
    ) -> MeasurementPlan:
        """The first version; a plan that exists is changed, not stated again."""
        if self._records.current_version_number(scope, plan_artifact_id(scenario_id)):
            raise MeasurementRefused(
                "sfx.measurement.plan_exists", f"scenario {scenario_id} has a plan; record a change with its reason"
            )
        return self._store(scope, work_item_id, scenario_id, terms, created_by, None, None)

    def change(
        self, scope: SfxScope, *, scenario_id: str, terms: PlanTerms, reason: str, created_by: PrincipalRef
    ) -> MeasurementPlan:
        previous = current_plan(self._records, scope, scenario_id)
        if terms == previous.terms:
            raise MeasurementRefused("sfx.measurement.no_change", "the terms equal the current version")
        if not reason.strip():
            raise MeasurementRefused("sfx.measurement.reason_missing", "a change needs a reason; state why")
        return self._store(scope, previous.work_item_id, scenario_id, terms, created_by, previous, reason)

    def history(
        self, scope: SfxScope, scenario_id: str, approvals: Sequence[ScenarioApprovalRef]
    ) -> tuple[PlanVersionView, ...]:
        """Every version, oldest first, for the report that shows what was promised and what changed."""
        plans = self._records.history(scope, plan_artifact_id(scenario_id), MeasurementPlan)
        covering = {item.approved_artifact_digest: item for item in approvals}
        return tuple(PlanVersionView(plan, covering.get(plan.canonical_digest)) for plan in plans)

    def _store(
        self,
        scope: SfxScope,
        work_item_id: str,
        scenario_id: str,
        terms: PlanTerms,
        created_by: PrincipalRef,
        previous: MeasurementPlan | None,
        reason: str | None,
    ) -> MeasurementPlan:
        try:
            plan = MeasurementPlan.sealed(
                tenant_id=scope.tenant_id,
                workspace_id=scope.workspace_id,
                work_item_id=work_item_id,
                scenario_id=scenario_id,
                artifact_id=plan_artifact_id(scenario_id),
                version=1 if previous is None else previous.version + 1,
                created_at=self._clock().isoformat(),
                created_by=created_by,
                terms=terms,
                change_reason=reason,
                previous_ref=None if previous is None else previous.artifact_ref(),
            )
        except ValidationError as error:
            first = error.errors()[0]
            where = "/".join(str(part) for part in first["loc"]) or "plan"
            raise MeasurementRefused("sfx.measurement.invalid", f"{where}: {first['msg']}") from error
        self._records.append_envelope(scope, plan)
        return plan


class LaunchGate:
    """No launch without the approval of exactly the current plan version."""

    def __init__(self, *, records: SfxArtifactStore, approvals: PlanApprovalCheck) -> None:
        self._records = records
        self._approvals = approvals

    def require(self, scope: SfxScope, scenario_id: str, approval: ScenarioApprovalRef | None) -> ArtifactVersionRef:
        plan = current_plan(self._records, scope, scenario_id)
        if approval is None:
            raise MeasurementRefused(
                "sfx.measurement.approval_missing",
                f"version {plan.version} of the plan of {scenario_id} has no approval; have a person approve it",
            )
        try:
            self._approvals.require_valid(approval, plan, approval_kind=PLAN_APPROVAL_KIND, contributors=())
        except ValueError as exc:
            raise MeasurementRefused(
                "sfx.measurement.approval_invalid", f"version {plan.version} of the plan of {scenario_id}: {exc}"
            ) from exc
        return plan.artifact_ref()
