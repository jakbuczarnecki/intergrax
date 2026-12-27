# © Artur Czarnecki. All rights reserved.

"""The records an external build leaves, and the operation that reads its delivery.

``BuildRecords`` is the one writer of a submission and of a delivered or failed job: the doors and
the mission driver use it. Nothing here polls or submits.
"""

from __future__ import annotations

from typing import Annotated, Literal

from ..contracts import (
    EngineeringHandoffRequest,
    EngineeringJobOutput,
    EngineeringJobRecord,
    PrincipalRef,
    ScenarioBlueprint,
    SefJobRef,
    SfxContractModel,
)
from ..contracts.base import ArrayOf, bounded
from ..persistence import SfxScope, SfxTransitionRejected
from . import commands as c
from .errors import SfxError
from .layer import SfxResult
from .lifecycle import ScenarioProgress
from .policy import SfxRequestContext
from .ports import SfxPorts, bound
from .support import (
    actor_of,
    command_operation,
    current_blueprint_ref,
    job_workspace,
    scope_of,
    stored_record,
    view_result,
)

_TERMINAL = ("SUCCEEDED", "FAILED", "DEAD_LETTERED")


class BuildRecords:
    """Stores the handoff request and the job result, and moves the lifecycle with them."""

    def __init__(self, ports: SfxPorts) -> None:
        self._ports = ports

    def submitted(
        self,
        scope: SfxScope,
        request: EngineeringHandoffRequest,
        job: SefJobRef,
        actor: PrincipalRef,
        *,
        reason: str = "engineering submission accepted",
    ) -> None:
        """An accepted submission opens the build; repeating it changes nothing."""
        progress = ScenarioProgress(self._ports, scope, request.scenario_id, actor)
        head = progress.head()
        if head is None:
            return
        records = bound(self._ports.records, "records")
        if records.get(scope, request.artifact_id, request.version, EngineeringHandoffRequest) is None:
            records.append(scope, request)
        if head.to != "APPROVED":
            return
        jobs = self._ports.jobs
        known = None if jobs is None else jobs.find(scope, request.scenario_id, request.artifact_ref())
        if known is not None and known.job_state in _TERMINAL:
            return
        progress.advance(head, "BUILDING", subject=request.artifact_ref(), evidence=(job.job_id,), reason=reason)

    def settled(
        self,
        scope: SfxScope,
        request: EngineeringHandoffRequest,
        job: SefJobRef,
        output: EngineeringJobOutput | None,
        actor: PrincipalRef,
    ) -> EngineeringJobRecord:
        """Store the verified or failed job once and move the scenario on."""
        record = bound(self._ports.jobs, "engineering jobs").record_delivery(
            scope,
            scenario_id=request.scenario_id,
            handoff_request_ref=request.artifact_ref(),
            sef_job_ref=job,
            output=output,
            recorded_by=actor,
            assignee_principal_id=bound(self._ports.job_worker_principal_id, "engineering job worker"),
        )
        ScenarioProgress(self._ports, scope, request.scenario_id, actor).follow_job(record)
        return record


class DeliveryView(SfxContractModel):
    """What one read of a delivery found. ``job`` exists only for a stored result."""

    delivery_state: Literal["WAITING", "UNVERIFIED", "FAILED", "SUCCEEDED"]
    sef_job_ref: SefJobRef
    failed_checks: ArrayOf[Annotated[str, bounded(64)]]
    job: EngineeringJobRecord | None


def _verify_delivery(ports: SfxPorts, command: c.VerifyDeliveryCommand, context: SfxRequestContext) -> SfxResult:
    scope = scope_of(context, command.workspace_id)
    actor = actor_of(context)
    records = bound(ports.records, "records")
    jobs = bound(ports.jobs, "engineering jobs")
    scenario_id = command.scenario_id
    request = stored_record(records, scope, scenario_id, command.handoff_request_ref, EngineeringHandoffRequest)
    blueprint = stored_record(records, scope, scenario_id, request.blueprint_ref, ScenarioBlueprint)
    adapter = bound(ports.agentic, "agentic engineering")
    submission, job_ref = adapter.submission(tenant_id=scope.tenant_id, request=request, blueprint=blueprint)
    delegated = submission.path == "DELEGATED"
    if delegated and command.mission_id is None:
        raise SfxError("sfx.validation.failed", "a delegated job is settled in its mission", pointer="/mission_id")
    builds = BuildRecords(ports)
    failed_checks: tuple[str, ...] = ()
    job = jobs.find(scope, scenario_id, request.artifact_ref())
    if job is not None and job.job_state in _TERMINAL:
        # Finishes an interrupted call; the stored result is never read or judged again.
        job = builds.settled(scope, request, job_ref, job.output, actor)
        state = "SUCCEEDED" if job.job_state == "SUCCEEDED" else "FAILED"
    else:
        progress = ScenarioProgress(ports, scope, scenario_id, actor)
        head = progress.head()
        if head is not None and current_blueprint_ref(records, scope, scenario_id) != request.blueprint_ref:
            raise SfxTransitionRejected("the delivery is of a superseded blueprint")
        state = adapter.delivery_state(tenant_id=scope.tenant_id, job=job_ref)
        output = None
        if state == "DELIVERED":
            tree = job_workspace(ports, scope, f"job-{request.artifact_ref().canonical_digest.partition(':')[2]}")
            state = "WAITING"
            if tree.is_dir():
                verification = adapter.verify_delivery(
                    tenant_id=scope.tenant_id, request=request, blueprint=blueprint, delivered_root=tree
                )
                output = verification.output if verification.verified else None
                state = "UNVERIFIED" if output is None else "SUCCEEDED"
                failed_checks = tuple(item.check_id for item in verification.checks if not item.passed)
        job = None
        if state in ("SUCCEEDED", "FAILED"):
            job = builds.settled(scope, request, job_ref, output, actor)
    if delegated and job is not None and command.mission_id is not None:
        # SEF-X publishes no job cost, so the use is closed as unmeasured.
        bound(ports.delegated, "delegated engineering")(actor).settle_delegated(
            tenant_id=scope.tenant_id,
            workspace_id=scope.workspace_id,
            scenario_id=scenario_id,
            mission_id=command.mission_id,
            intent_id=job_ref.intent_id,
            measured_cost=None,
        )
    view = DeliveryView(delivery_state=state, sef_job_ref=job_ref, failed_checks=failed_checks, job=job)
    return view_result("sfx.verify_delivery", "sfx.delivery_view.v1", view)


DELIVERY_OPERATIONS = (command_operation("sfx.verify_delivery", "L2", c.VerifyDeliveryCommand, _verify_delivery),)
