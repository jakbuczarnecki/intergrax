# © Artur Czarnecki. All rights reserved.

"""What is checked before a diagnosis starts: the approved version, then the frequency and cost limits.

The places in a window are taken by compare-and-swap on one row of the platform conditional document
store, so concurrent starts cannot pass a limit together; the same start key takes one place.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from intergrax.integrations.contracts.document_store import ConditionalDocumentStore, DocumentRecord
from intergrax.integrations.contracts.document_store_process_durability import (
    document_store_survives_process_restart,
)
from intergrax.queueing.contracts.task_queue import TaskQueue

from ..deployment import (
    AdmissionGate,
    DeploymentRecord,
    DeploymentRefused,
    DeploymentStarter,
    StartLedger,
    SuspensionBoard,
)
from ..deployment.ledger import instant, start_digest
from ..deployment.starter import start_partition
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import SfxScope
from .contracts import DiagnosisLimits
from .service import DiagnosisScheduleService

_ROW = "diagnosis-limits"
_CAS_ATTEMPTS = 100


class DiagnosisGuard:
    enforces_schedule: bool = True

    def __init__(self, *, schedules: DiagnosisScheduleService, store: ConditionalDocumentStore) -> None:
        if not document_store_survives_process_restart(store):
            raise DeploymentRefused(
                "sfx.diagnosis.store_not_durable", "limits would be forgotten by a restart; hand in a durable store"
            )
        self._schedules = schedules
        self._store = store

    def admit(self, scope: SfxScope, record: DeploymentRecord, key: str, at: datetime, *, repeat: bool) -> None:
        schedule = self._schedules.current(scope, record.scenario_id, record.deployment_id)
        if schedule is None:
            raise DeploymentRefused(
                "sfx.diagnosis.not_scheduled",
                f"{record.deployment_id} has no schedule of an approved diagnosis; schedule it first",
            )
        self._schedules.require_approved(scope, schedule, record)
        # A start that was claimed before holds its place already.
        if not repeat:
            self._reserve(start_partition(scope, record), start_digest(key), at, schedule.limits)

    def _reserve(self, partition: str, digest: str, at: datetime, limits: DiagnosisLimits) -> None:
        opened = at - timedelta(seconds=limits.window_seconds)
        for _ in range(_CAS_ATTEMPTS):
            row = self._store.get(partition, _ROW)
            taken = [] if row is None else list(row.data["starts"])
            kept = [entry for entry in taken if datetime.fromisoformat(entry[1]) > opened]
            if any(entry[0] == digest for entry in kept):
                return
            if len(kept) >= limits.max_starts:
                raise DeploymentRefused(
                    "sfx.diagnosis.frequency_limit",
                    f"{len(kept)} starts within {limits.window_seconds} seconds reach the limit "
                    f"{limits.max_starts}; wait or schedule with another limit",
                )
            reserved = (len(kept) + 1) * limits.cost_per_start_minor_units
            if reserved > limits.cost_budget_minor_units:
                raise DeploymentRefused(
                    "sfx.diagnosis.cost_limit",
                    f"one more start would reserve {reserved} {limits.currency} minor units of "
                    f"{limits.cost_budget_minor_units}; wait or schedule with another budget",
                )
            replacement = DocumentRecord(
                partition_key=partition, row_key=_ROW, data={"starts": [*kept, [digest, instant(at)]]}
            )
            if row is None:
                if self._store.put_if_absent(replacement):
                    return
            elif self._store.replace_if_match(expected=row, replacement=replacement):
                return
        raise DeploymentRefused("sfx.diagnosis.limit_busy", "the limit row keeps changing; deliver the start again")


def diagnosis_starter(
    *,
    schedules: DiagnosisScheduleService,
    records: SfxArtifactStore,
    gate: AdmissionGate,
    store: ConditionalDocumentStore,
    queue: TaskQueue,
    board: SuspensionBoard,
    clock: Callable[[], datetime],
    grace: timedelta = timedelta(minutes=1),
) -> DeploymentStarter:
    """The starter of SFP-S11-02 for diagnostic deployments: nothing unscheduled or over a limit starts."""
    return DeploymentStarter(
        records=records,
        gate=gate,
        ledger=StartLedger(store),
        queue=queue,
        board=board,
        clock=clock,
        grace=grace,
        guard=DiagnosisGuard(schedules=schedules, store=store),
    )
