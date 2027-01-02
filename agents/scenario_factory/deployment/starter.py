# © Artur Czarnecki. All rights reserved.

"""Starts of a deployed scenario by schedule, event or person, admitted as jobs of the platform queue.

One start has one key. The first writer of the key in the ``StartLedger`` starts it; every later
delivery is recorded as a double start and the queue's idempotency key keeps it at one job. The
admission decision is read again before each start. A start that is found late is recorded as missed
and is not run afterwards. Events and person requests are known to be missed only against the list of
what their source sent. A suspended deployment starts nothing (SFP-S11-05).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, Protocol

from intergrax.queueing.contracts.task_queue import TaskQueue, TaskRequest
from pydantic import TypeAdapter, ValidationError

from ..canonical import canonical_json_bytes
from ..contracts import Identifier, PrincipalRef
from ..persistence.artifacts import SfxArtifactStore
from ..persistence.scope import DEPLOYMENT_RECORD_KIND, DIAGNOSIS_SCHEDULE_KIND, SfxScope, sfx_artifact_id
from .admission import AdmissionGate
from .contracts import DeploymentRecord, TriggerKind
from .errors import DeploymentRefused
from .journal import RunRef
from .ledger import CLOCK_ROW, WATERMARK_ROW, StartLedger, instant, start_digest
from .partitions import partition_of
from .schedule import recurrence_rule
from .service import read_deployment
from .suspension import SuspensionBoard

START_TASK_NAME = "sfx.deployment.start"
_IDENTIFIER: TypeAdapter[str] = TypeAdapter(Identifier)
_TICK = timedelta(microseconds=1)

StartStatus = Literal["STARTED", "DUPLICATE", "LATE"]
Coverage = Literal["CHECKED_AGAINST_SOURCE", "NOT_MEASURED"]


@dataclass(frozen=True, slots=True)
class StartOutcome:
    """``task_id`` is the one queue job of this start; ``None`` for a late start, which gets none."""

    status: StartStatus
    key: str
    task_id: str | None


@dataclass(frozen=True, slots=True)
class TickResult:
    started: tuple[StartOutcome, ...] = ()
    missed: tuple[str, ...] = ()
    refused: tuple[str, ...] = ()
    clock_went_back: bool = False
    #: False when more occurrences are due than one tick examines; tick again.
    complete: bool = True


@dataclass(frozen=True, slots=True)
class ReconcileResult:
    missed: tuple[str, ...]
    #: Whether missed events and person requests could be looked for at all.
    source_coverage: Coverage


def event_key(event_type: str, event_id: str) -> str:
    event_type, event_id = _identifier("event_type", event_type), _identifier("event_id", event_id)
    return f"EVENT:{len(event_type)}:{event_type}:{event_id}"


def person_key(request_id: str) -> str:
    return f"PERSON:{_identifier('request_id', request_id)}"


def start_partition(scope: SfxScope, record: DeploymentRecord) -> str:
    return partition_of("sfx.deployment", scope.tenant_id, scope.workspace_id, record.scenario_id, record.deployment_id)


def _identifier(name: str, value: str) -> str:
    try:
        return _IDENTIFIER.validate_python(value)
    except ValidationError as exc:
        raise DeploymentRefused(
            "sfx.deployment.start_invalid", f"{name} is not an identifier of at most 256 characters; send a valid one"
        ) from exc


class StartGuard(Protocol):
    """A further check before a start is claimed; it refuses with ``DeploymentRefused``."""

    #: True only for the guard that applies a deployment's diagnosis schedule.
    enforces_schedule: bool

    def admit(self, scope: SfxScope, record: DeploymentRecord, key: str, at: datetime, *, repeat: bool) -> None:
        """``repeat`` says this key was claimed by an earlier delivery."""
        ...


class DeploymentStarter:
    def __init__(
        self,
        *,
        records: SfxArtifactStore,
        gate: AdmissionGate,
        ledger: StartLedger,
        queue: TaskQueue,
        board: SuspensionBoard,
        clock: Callable[[], datetime],
        grace: timedelta = timedelta(minutes=1),
        tick_limit: int = 500,
        guard: StartGuard | None = None,
    ) -> None:
        self._records = records
        self._gate = gate
        self._ledger = ledger
        self._queue = queue
        self._board = board
        self._clock = clock
        self._grace = grace
        self._tick_limit = tick_limit
        self._guard = guard

    # Ways to start.

    def event(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, *, event_type: str, event_id: str
    ) -> StartOutcome:
        record = self._record(scope, scenario_id, deployment_id)
        key = event_key(event_type, event_id)
        if event_type not in record.start.event_types:
            raise DeploymentRefused(
                "sfx.deployment.trigger_not_planned", f"event type {event_type} does not start {deployment_id}"
            )
        return self._deliver(scope, record, key, "EVENT", self._now(scope, record))

    def person(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, *, request_id: str, requested_by: PrincipalRef
    ) -> StartOutcome:
        record = self._record(scope, scenario_id, deployment_id)
        key = person_key(request_id)
        if not record.start.person:
            raise DeploymentRefused("sfx.deployment.trigger_not_planned", f"{deployment_id} is not started by a person")
        if requested_by.actor_kind != "HUMAN":
            raise DeploymentRefused("sfx.deployment.not_a_person", "a person start is asked for by a person")
        return self._deliver(scope, record, key, "PERSON", self._now(scope, record))

    def tick(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> TickResult:
        """Start the occurrences that are due and record the ones that were missed."""
        record = self._record(scope, scenario_id, deployment_id)
        spec = record.start.schedule
        if spec is None:
            raise DeploymentRefused("sfx.deployment.trigger_not_planned", f"{deployment_id} has no schedule")
        rule = recurrence_rule(spec, tenant_id=scope.tenant_id, deployment_id=deployment_id)
        partition = start_partition(scope, record)
        now = self._aware_now()
        seen = self._ledger.read_instant(partition, CLOCK_ROW)
        if seen is not None and now < seen - self._grace:
            detail = f"the clock reads {instant(now)} after {instant(seen)}; correct it or accept it"
            self._ledger.anomaly(partition, "CLOCK_WENT_BACK", instant(now), now, detail)
            return TickResult(clock_went_back=True)
        self._ledger.advance(partition, CLOCK_ROW, now)
        after = self._ledger.read_instant(partition, WATERMARK_ROW) or (
            max(rule.start, self._first_deployed(scope, record)) - _TICK
        )
        due = rule.occurrences_between(after, now, self._tick_limit + 1)
        complete = len(due) <= self._tick_limit
        started: list[StartOutcome] = []
        missed: list[str] = []
        refused: list[str] = []
        for occurrence in due[: self._tick_limit]:
            key = f"SCHEDULE:{instant(occurrence)}"
            if now - occurrence > self._grace:
                if self._ledger.claim(partition, key, "SCHEDULE", now, missed=True):
                    self._ledger.mark_missed(partition, key, now, "the occurrence passed without a start")
                    missed.append(key)
                continue
            try:
                outcome = self._deliver(scope, record, key, "SCHEDULE", now)
            except DeploymentRefused:
                refused.append(key)
                continue
            if outcome.status != "LATE":  # recorded as missed before a clock was accepted: not run again
                started.append(outcome)
        examined = now if complete else due[self._tick_limit - 1]
        self._ledger.advance(partition, WATERMARK_ROW, examined)
        return TickResult(tuple(started), tuple(missed), tuple(refused), complete=complete)

    # Finding what did not happen.

    def reconcile(
        self, scope: SfxScope, scenario_id: str, deployment_id: str, *, sent_by_source: Sequence[str] | None = None
    ) -> ReconcileResult:
        """Record accepted starts that never reached the queue and sent ones that never arrived.

        ``sent_by_source`` holds the ``event_key`` and ``person_key`` values the source says it sent.
        """
        record = self._record(scope, scenario_id, deployment_id)
        partition = start_partition(scope, record)
        now = self._now(scope, record)
        if any(not key.startswith(("EVENT:", "PERSON:")) for key in sent_by_source or ()):
            raise DeploymentRefused("sfx.deployment.start_invalid", "name what was sent by event_key or person_key")
        missed: list[str] = []
        for fact in self._ledger.starts(partition):
            key = str(fact["key"])
            overdue = now - datetime.fromisoformat(str(fact["at"])) > self._grace
            if not fact["missed"] and (self._ledger.admitted(partition, key) or not overdue):
                continue
            if self._ledger.mark_missed(partition, key, now, "accepted but never admitted to the queue"):
                missed.append(key)
        for key in sent_by_source or ():
            trigger: TriggerKind = "EVENT" if key.startswith("EVENT:") else "PERSON"
            if self._ledger.claim(partition, key, trigger, now, missed=True):
                self._ledger.mark_missed(partition, key, now, "the source sent it and no start is recorded")
                missed.append(key)
        coverage: Coverage = "NOT_MEASURED" if sent_by_source is None else "CHECKED_AGAINST_SOURCE"
        return ReconcileResult(tuple(missed), coverage)

    def accept_clock(self, scope: SfxScope, scenario_id: str, deployment_id: str, *, accepted_by: PrincipalRef) -> None:
        """A person states that the clock is right now, after it had jumped; recorded starts stay."""
        if accepted_by.actor_kind != "HUMAN":
            raise DeploymentRefused("sfx.deployment.not_a_person", "only a person accepts a clock")
        record = self._record(scope, scenario_id, deployment_id)
        partition = start_partition(scope, record)
        now = self._aware_now()
        self._ledger.reset(partition, CLOCK_ROW, now)
        self._ledger.reset(partition, WATERMARK_ROW, now)
        self._ledger.anomaly(partition, "CLOCK_ACCEPTED", instant(now), now, f"accepted by {accepted_by.principal_id}")

    def anomalies(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> list[Mapping[str, Any]]:
        record = self._record(scope, scenario_id, deployment_id)
        return self._ledger.anomalies(start_partition(scope, record))

    # Internals.

    def _record(self, scope: SfxScope, scenario_id: str, deployment_id: str) -> DeploymentRecord:
        return read_deployment(self._records, scope, scenario_id, deployment_id)

    def _first_deployed(self, scope: SfxScope, record: DeploymentRecord) -> datetime:
        artifact_id = sfx_artifact_id(record.scenario_id, DEPLOYMENT_RECORD_KIND, record.deployment_id)
        first = self._records.history(scope, artifact_id, DeploymentRecord)[0]
        return datetime.fromisoformat(first.created_at)

    def _aware_now(self) -> datetime:
        now = self._clock()
        if now.utcoffset() is None:
            raise DeploymentRefused("sfx.deployment.clock_naive", "the clock has no time zone; hand in a UTC clock")
        return now

    def _now(self, scope: SfxScope, record: DeploymentRecord) -> datetime:
        """Never earlier than the latest time seen, so a clock set back revives no expired decision."""
        partition = start_partition(scope, record)
        now = self._aware_now()
        seen = self._ledger.read_instant(partition, CLOCK_ROW)
        if seen is not None and seen > now:
            return seen
        self._ledger.advance(partition, CLOCK_ROW, now)
        return now

    def _deliver(
        self, scope: SfxScope, record: DeploymentRecord, key: str, trigger: TriggerKind, at: datetime
    ) -> StartOutcome:
        partition = start_partition(scope, record)
        try:
            epoch = self._board.require_active(scope, record.scenario_id, record.deployment_id)
            self._gate.require(
                record.admission.decision_id,
                tenant_id=scope.tenant_id,
                environment_class=record.environment_class,
                package=record.package,
                at=at,
            )
            self._require_schedule_guard(scope, record)
            if self._guard is not None:
                repeat = self._ledger.fact(partition, key) is not None
                self._guard.admit(scope, record, key, at, repeat=repeat)
        except DeploymentRefused as exc:
            self._ledger.anomaly(partition, "REFUSED_START", key, at, exc.code)
            raise
        if not self._ledger.claim(partition, key, trigger, at, missed=False):
            fact = self._ledger.fact(partition, key)
            if self._ledger.missed(partition, key) or (fact is not None and fact["missed"]):
                self._ledger.anomaly(partition, "LATE_DELIVERY", key, at, "recorded as missed before; not run")
                return StartOutcome("LATE", key, None)
            self._ledger.anomaly(partition, "DOUBLE_DELIVERY", key, at, "this start was delivered before")
            # The first delivery may have died before the queue; the idempotency key keeps it at one job.
            return StartOutcome("DUPLICATE", key, self._admit(scope, record, partition, key, epoch))
        return StartOutcome("STARTED", key, self._admit(scope, record, partition, key, epoch))

    def _require_schedule_guard(self, scope: SfxScope, record: DeploymentRecord) -> None:
        """A scheduled diagnosis has limits and an approval; a starter that reads neither starts nothing."""
        if self._guard is not None and self._guard.enforces_schedule:
            return
        artifact_id = sfx_artifact_id(record.scenario_id, DIAGNOSIS_SCHEDULE_KIND, record.deployment_id)
        if self._records.current_version_number(scope, artifact_id) > 0:
            raise DeploymentRefused(
                "sfx.diagnosis.guard_required",
                f"{record.deployment_id} has a diagnosis schedule; start it through diagnosis_starter",
            )

    def _admit(self, scope: SfxScope, record: DeploymentRecord, partition: str, key: str, epoch: int) -> str:
        self._board.journal.accept(RunRef(scope, record.scenario_id, record.deployment_id, key), epoch)
        digest = start_digest(f"{partition}\x1f{key}")
        payload = {
            "workspace_id": scope.workspace_id,
            "scenario_id": record.scenario_id,
            "deployment_id": record.deployment_id,
            "package_checksum": record.package.package_checksum,
            "start": key,
        }
        handle = self._queue.enqueue(
            TaskRequest(
                tenant_id=scope.tenant_id,
                run_id=f"sfx-start-{digest[:32]}",
                task_name=START_TASK_NAME,
                payload=canonical_json_bytes(payload),
                idempotency_key=f"{START_TASK_NAME}:{digest}",
            )
        )
        self._ledger.mark_admitted(partition, key, handle.task_id)
        return handle.task_id
