# © Artur Czarnecki. All rights reserved.

"""One mission step as a job of the platform queue; no worker or scheduler of its own.

A step is refused before anything is queued while ``BOUNDED_AUTONOMOUS`` is not activated.
The queue row is claimed by the call that enqueues it and kept alive while the driver works;
the driver's own compare-and-swap and grant use ids make a repeated step safe, so a row has no
idempotency key. What the step decided, a stop included, is in the mission record.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import ClassVar, Final, Literal, Protocol

from intergrax.contracts.lease_claim import StaleClaimError
from intergrax.queueing.contracts.task_queue import TaskRequest
from intergrax.queueing.providers.document_store.document_store_task_queue import (
    DocumentStoreTaskQueue,
    TaskRowClaimContext,
)

from ..autonomy import AutonomyGrantService
from ..canonical import canonical_json_bytes
from ..contracts import Identifier, PrincipalRef, SfxRecord
from ..jobs.lease import LeaseKeeper
from ..persistence import MissionStore, SfxArtifactStore, SfxScope
from .driver import MissionDriver, StepResult
from .errors import MissionRefused
from .ports import MissionOrder
from .stops import MissionState

MISSION_STEP_TASK_NAME: Final = "sfx.mission.step"
#: The ``job_id`` of ``sfx.run_job`` that asks for one step of the mission named after it.
MISSION_STEP_PREFIX: Final = "mission-step:"


class MissionStepView(SfxRecord):
    """What one step did; not an authority and never persisted."""

    SCHEMA_ID: ClassVar[str] = "sfx.mission_step.v1"

    schema_version: Literal["sfx.mission_step.v1"]
    tenant_id: Identifier
    scenario_id: Identifier
    mission_id: Identifier
    action: Identifier
    state: MissionState | None
    candidate_id: Identifier | None
    stop_code: Identifier | None


class MissionOrders(Protocol):
    """What the composition knows about one approved mission; ``None`` is not known."""

    def order(self, scope: SfxScope, scenario_id: str, mission_id: str) -> MissionOrder | None: ...


@dataclass(frozen=True, slots=True)
class MissionStepService:
    records: SfxArtifactStore
    grants: AutonomyGrantService
    queue: DocumentStoreTaskQueue
    #: Builds the driver of one order; None while the composition cannot run candidates.
    drivers: Callable[[SfxScope, MissionOrder], MissionDriver] | None = None
    #: No composition states mission orders yet.
    orders: MissionOrders | None = None
    lease_seconds: int = 900

    def step(self, scope: SfxScope, scenario_id: str, mission_id: str, *, worker: PrincipalRef) -> StepResult:
        """Advance the mission by at most one step, or refuse with ``MissionRefused``."""
        mission = MissionStore(self.records).mission(scope, scenario_id, mission_id)
        if mission is None:
            raise MissionRefused("unknown", "no such mission in this scope")
        # First, so that no step of any mission gets further while the switch is off.
        if not self.grants.activated:
            raise MissionRefused("not_activated", "BOUNDED_AUTONOMOUS is not activated")
        if mission.execution_mode != "BOUNDED_AUTONOMOUS":
            raise MissionRefused("mode", "only a BOUNDED_AUTONOMOUS mission is driven")
        order = None if self.orders is None else self.orders.order(scope, scenario_id, mission_id)
        if order is None:
            raise MissionRefused("order_unavailable", "the inputs of this mission are not composed")
        if (order.scenario_id, order.mission_id) != (scenario_id, mission_id):
            raise MissionRefused("unknown", "the order is of another mission")
        if self.drivers is None:
            raise MissionRefused("driver_unavailable", "this host cannot run mission candidates")
        return self._run(scope, order, self.drivers(scope, order), worker)

    def _run(self, scope: SfxScope, order: MissionOrder, driver: MissionDriver, worker: PrincipalRef) -> StepResult:
        handle = self.queue.enqueue(
            TaskRequest(
                tenant_id=scope.tenant_id,
                run_id=f"{order.mission_id}.{uuid.uuid4().hex}",
                task_name=MISSION_STEP_TASK_NAME,
                payload=canonical_json_bytes(
                    {
                        "workspace_id": scope.workspace_id,
                        "scenario_id": order.scenario_id,
                        "mission_id": order.mission_id,
                    }
                ),
            )
        )
        claim = self.queue.claim_task_for_wake(
            handle, claim_context=TaskRowClaimContext(owner_id=worker.principal_id, lease_seconds=self.lease_seconds)
        )
        if claim is None:
            return StepResult("CONFLICT", None)
        lease = LeaseKeeper(self.queue, handle, claim.presented_claim, lease_seconds=self.lease_seconds)
        try:
            with lease:
                result = driver.step(scope, order)
        except Exception as error:
            with suppress(StaleClaimError):
                self.queue.mark_failed(handle, error_message=type(error).__name__, presented_claim=lease.claim)
            raise
        with suppress(StaleClaimError):
            self.queue.mark_succeeded(handle, presented_claim=lease.claim)
        return result
