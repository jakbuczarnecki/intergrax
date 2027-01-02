# © Artur Czarnecki. All rights reserved.

"""AHS-W6-06: retention, legal hold and purge over the ADAS stores, authorized and audited.

The archive is changed first: it decides which runs are held or expired, and the other stores
follow it. Every operation is safe to repeat, also after a crash between two stores. A run in
progress is never touched. Records of the Budget, Memory and promotion owners are not deleted
here; the report names them.

Promotion operations and activation verifications are an audit record: a compaction or a purge
keeps them. The promotion journal is only read, so that a candidate with a pending operation or
an unverified activation stays; a deployed candidate stays by its deployment state.

Every destructive store operation requires the ``AdasDataAuthorization`` of the control-plane
decision (see ``data_authorization`` for what this does and does not protect).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from intergrax.contracts.agent_run import RequestIdentity, canonical_principal_id_from_request_identity
from intergrax.contracts.control_plane_mutation import ControlPlaneMutationRequest, ControlPlaneMutationRisk
from intergrax.contracts.execution_identity import (
    AttemptId,
    EventId,
    ExecutionId,
    RunId,
    TaskId,
    mint_event_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.runtime_event import RuntimeEvent
from intergrax.contracts.runtime_event_type import RuntimeEventType
from intergrax.runtime.adaptive.agent_design_search.archive import (
    AdasArchiveRemovalReport,
    AdasRetentionPolicy,
    AgentDesignArchiveRetention,
    require_archive_read_scope,
)
from intergrax.runtime.adaptive.agent_design_search.data_authorization import (
    AdasDataAction,
    AdasDataAuthorization,
    AdasDataLifecycleRefused,
    _issue_data_authorization,
    _revoke_data_authorization,
)
from intergrax.runtime.adaptive.agent_design_search.experience_usage import InMemoryExperienceUsageJournal
from intergrax.runtime.adaptive.agent_design_search.promotion_journal import PromotionOperationJournal
from intergrax.runtime.adaptive.agent_design_search.search_budget_store import SQLiteAdasSearchBudgetStore
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    InMemorySelectionReportStore,
    SQLiteSelectionReportStore,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.stage_lifecycle import EVENT_KIND_PREFIX
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    InMemoryAdasStageRecordStore,
    SQLiteAdasStageRecordStore,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import InMemoryW2Store
from intergrax.runtime.events.event_bus import RuntimeEventBus
from intergrax.runtime.governance.control_plane_mutation_authorization import (
    ControlPlaneMutationAuthorizationBoundary,
)

DATA_LIFECYCLE_RESOURCE_TYPE = "adas.data_lifecycle"

#: Records this service never deletes: they belong to another owner.
RETAINED_BY_OTHER_OWNERS = (
    "budget accounting (adas_budget_scopes, adas_budget_executions, execution aggregate accounting)",
    "Memory trusted experience",
    "promotion operation journal, activation verifications and agent registrations (audit record)",
    "Governance approvals",
)


class AdasDataPhase(StrEnum):
    AUTHORIZED = "authorized"
    REFUSED = "refused"
    COMPLETED = "completed"


class AdasStoreStatus(StrEnum):
    DONE = "done"
    FAILED = "failed"
    # Not attempted, because what it must keep could not be established.
    SKIPPED = "skipped"
    NOT_CONFIGURED = "not_configured"


class AdasStoreOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    store: str
    status: AdasStoreStatus
    removed: int = Field(default=0, ge=0)
    #: Type of the error only: a message could carry stored content.
    error: str | None = None


class AdasDataLifecycleReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action: AdasDataAction
    operation_id: str
    tenant_id: str
    workspace_id: str
    outcomes: tuple[AdasStoreOutcome, ...]
    held_candidate_ids: tuple[str, ...] = ()
    held_search_run_ids: tuple[str, ...] = ()
    #: Kept because of an active deployment or an unfinished promotion: finish or withdraw it and repeat.
    active_candidate_ids: tuple[str, ...] = ()
    active_deployment_search_run_ids: tuple[str, ...] = ()
    in_progress_search_run_ids: tuple[str, ...] = ()
    retained_by_other_owners: tuple[str, ...] = RETAINED_BY_OTHER_OWNERS
    #: False: the operation ran and its completion event could not be recorded.
    completion_audited: bool = True

    @property
    def failed_stores(self) -> tuple[str, ...]:
        bad = (AdasStoreStatus.FAILED, AdasStoreStatus.SKIPPED)
        return tuple(item.store for item in self.outcomes if item.status in bad)


@dataclass(frozen=True, slots=True)
class AdasHoldResult:
    changed: bool
    completion_audited: bool


class AdasDataLifecycleEvent(BaseModel):
    """Audit record of one operation: identities and counts, never evidence content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: EventId
    timestamp: datetime
    action: AdasDataAction
    phase: AdasDataPhase
    operation_id: str
    tenant_id: str
    workspace_id: str
    actor: str
    candidate_id: str | None = None
    outcomes: tuple[AdasStoreOutcome, ...] = ()


class AdasDataLifecycleEventSink(Protocol):
    def emit(self, event: AdasDataLifecycleEvent) -> None: ...


@dataclass(frozen=True, slots=True)
class RuntimeBusDataLifecycleEventSink:
    """Publishes on the runtime event bus, as ``RuntimeBusStageEventSink`` does for stage events."""

    bus: RuntimeEventBus
    task_id: TaskId
    run_id: RunId
    attempt_id: AttemptId
    execution_id: ExecutionId

    def emit(self, event: AdasDataLifecycleEvent) -> None:
        runtime_event = RuntimeEvent(
            event_id=event.event_id,
            tenant_id=event.tenant_id,
            task_id=self.task_id,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
            event_type=RuntimeEventType.DOMAIN_SIGNAL,
            event_kind=f"{EVENT_KIND_PREFIX}agent_design.data_lifecycle.{event.action.value}.{event.phase.value}",
            phase=ExecutionPhase.FINALIZATION,
            payload=event.model_dump(mode="json"),
            timestamp=event.timestamp,
            correlation_id=event.operation_id,
        )
        self.bus.record(runtime_event, tenant_id=event.tenant_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class AdasDataStores:
    """Every store of one host. ``None`` states that the host has no such store."""

    archive: AgentDesignArchiveRetention
    stage_records: InMemoryAdasStageRecordStore | SQLiteAdasStageRecordStore | None
    budget: SQLiteAdasSearchBudgetStore | None
    w2: InMemoryW2Store | None
    trial_journal: SQLiteAdasTrialJournal | None
    usage_journal: InMemoryExperienceUsageJournal | SQLiteExperienceUsageJournal | None
    selection_reports: InMemorySelectionReportStore | SQLiteSelectionReportStore | None
    #: Read only: it names the candidates a removal must keep. Nothing in it is ever deleted.
    promotion_journal: PromotionOperationJournal | None


class _RunPurge(Protocol):
    def purge_scope(
        self,
        tenant_id: str,
        workspace_id: str,
        *,
        authorization: AdasDataAuthorization,
        held_search_run_ids: frozenset[str] = frozenset(),
        only_search_run_ids: frozenset[str] | None = None,
    ) -> int: ...


#: Actions that remove data or a protection of it.
_DESTRUCTIVE = frozenset({AdasDataAction.RELEASE_LEGAL_HOLD, AdasDataAction.COMPACT, AdasDataAction.PURGE})


@dataclass(frozen=True, slots=True, kw_only=True)
class AdasDataOperationAuthorizer:
    """The one control-plane decision and audit trail for operations on ADAS data."""

    control_plane: ControlPlaneMutationAuthorizationBoundary
    events: AdasDataLifecycleEventSink
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def authorize(
        self,
        action: AdasDataAction,
        principal: RequestIdentity,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        candidate_id: str | None = None,
    ) -> AdasDataAuthorization:
        """The issued authorization; a refusal and a decision that cannot be audited raise."""
        require_archive_read_scope(tenant_id=tenant_id, workspace_id=workspace_id)
        if not operation_id.strip():
            raise ValueError("operation_id is required")
        try:
            actor = canonical_principal_id_from_request_identity(principal)
        except ValueError as error:
            raise AdasDataLifecycleRefused("principal has no identity") from error
        permitted = principal.tenant_id == tenant_id and self._decision(
            action, principal, tenant_id, workspace_id, operation_id, candidate_id
        )
        phase = AdasDataPhase.AUTHORIZED if permitted else AdasDataPhase.REFUSED
        # Emitted before the effect: an operation that cannot be audited does not run.
        self.emit(action, phase, actor, tenant_id, workspace_id, operation_id, candidate_id=candidate_id)
        if not permitted:
            raise AdasDataLifecycleRefused(f"{action.value} refused")
        return _issue_data_authorization(
            actor=actor,
            action=action,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            operation_id=operation_id,
            candidate_id=candidate_id,
        )

    def _decision(
        self,
        action: AdasDataAction,
        principal: RequestIdentity,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        candidate_id: str | None,
    ) -> bool:
        request = ControlPlaneMutationRequest(
            mutation_id=operation_id,
            mutation_type=f"adas.data.{action.value}",
            principal=principal,
            resource_scope=f"adas.tenant:{tenant_id}.workspace:{workspace_id}",
            resource_type=DATA_LIFECYCLE_RESOURCE_TYPE,
            resource_id=candidate_id or "scope",
            current_revision="retained",
            target_revision=action.value,
            risk_classification=ControlPlaneMutationRisk.HIGH
            if action in _DESTRUCTIVE
            else ControlPlaneMutationRisk.MEDIUM,
        )
        return self.control_plane.authorize(request).permitted

    def emit(
        self,
        action: AdasDataAction,
        phase: AdasDataPhase,
        actor: str,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        *,
        candidate_id: str | None = None,
        outcomes: tuple[AdasStoreOutcome, ...] = (),
    ) -> None:
        self.events.emit(
            AdasDataLifecycleEvent(
                event_id=mint_event_id(),
                timestamp=self.clock(),
                action=action,
                phase=phase,
                operation_id=operation_id,
                tenant_id=tenant_id,
                workspace_id=workspace_id,
                actor=actor,
                candidate_id=candidate_id,
                outcomes=outcomes,
            )
        )


@dataclass(frozen=True, kw_only=True)
class AdasDataLifecycleService:
    """The one path for hold, release, compaction and purge of ADAS data."""

    stores: AdasDataStores
    control_plane: ControlPlaneMutationAuthorizationBoundary
    events: AdasDataLifecycleEventSink
    retention_policy: AdasRetentionPolicy
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)

    def place_legal_hold(
        self, candidate_id: str, *, principal: RequestIdentity, tenant_id: str, workspace_id: str, operation_id: str
    ) -> AdasHoldResult:
        with self._authorized(
            AdasDataAction.PLACE_LEGAL_HOLD, principal, tenant_id, workspace_id, operation_id, candidate_id
        ) as authorization:
            changed = self.stores.archive.place_legal_hold(
                candidate_id, authorization=authorization, tenant_id=tenant_id, workspace_id=workspace_id
            )
        audited = self._completed(
            AdasDataAction.PLACE_LEGAL_HOLD,
            authorization.actor,
            tenant_id,
            workspace_id,
            operation_id,
            candidate_id=candidate_id,
        )
        return AdasHoldResult(changed, audited)

    def release_legal_hold(
        self, candidate_id: str, *, principal: RequestIdentity, tenant_id: str, workspace_id: str, operation_id: str
    ) -> AdasHoldResult:
        with self._authorized(
            AdasDataAction.RELEASE_LEGAL_HOLD, principal, tenant_id, workspace_id, operation_id, candidate_id
        ) as authorization:
            changed = self.stores.archive.release_legal_hold(
                candidate_id, authorization=authorization, tenant_id=tenant_id, workspace_id=workspace_id
            )
        audited = self._completed(
            AdasDataAction.RELEASE_LEGAL_HOLD,
            authorization.actor,
            tenant_id,
            workspace_id,
            operation_id,
            candidate_id=candidate_id,
        )
        return AdasHoldResult(changed, audited)

    def compact(
        self,
        *,
        principal: RequestIdentity,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        active_search_run_ids: frozenset[str],
    ) -> AdasDataLifecycleReport:
        """Apply the retention policy. ``active_search_run_ids``: runs the host knows to be running."""
        return self._run(
            AdasDataAction.COMPACT, principal, tenant_id, workspace_id, operation_id, active_search_run_ids
        )

    def purge(
        self,
        *,
        principal: RequestIdentity,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        active_search_run_ids: frozenset[str],
    ) -> AdasDataLifecycleReport:
        """Remove everything of one scope except held and running runs."""
        return self._run(AdasDataAction.PURGE, principal, tenant_id, workspace_id, operation_id, active_search_run_ids)

    # -- authorization and audit

    def _authorizer(self) -> AdasDataOperationAuthorizer:
        return AdasDataOperationAuthorizer(control_plane=self.control_plane, events=self.events, clock=self.clock)

    @contextmanager
    def _authorized(
        self,
        action: AdasDataAction,
        principal: RequestIdentity,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        candidate_id: str | None = None,
    ) -> Iterator[AdasDataAuthorization]:
        """One decision, usable by the stores until this operation ends; a repeat decides again."""
        authorization = self._authorizer().authorize(
            action, principal, tenant_id, workspace_id, operation_id, candidate_id
        )
        try:
            yield authorization
        finally:
            _revoke_data_authorization(authorization)

    def _emit(
        self,
        action: AdasDataAction,
        phase: AdasDataPhase,
        actor: str,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        *,
        candidate_id: str | None = None,
        outcomes: tuple[AdasStoreOutcome, ...] = (),
    ) -> None:
        self._authorizer().emit(
            action,
            phase,
            actor,
            tenant_id,
            workspace_id,
            operation_id,
            candidate_id=candidate_id,
            outcomes=outcomes,
        )

    def _completed(
        self,
        action: AdasDataAction,
        actor: str,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        *,
        candidate_id: str | None = None,
        outcomes: tuple[AdasStoreOutcome, ...] = (),
    ) -> bool:
        try:
            self._emit(
                action,
                AdasDataPhase.COMPLETED,
                actor,
                tenant_id,
                workspace_id,
                operation_id,
                candidate_id=candidate_id,
                outcomes=outcomes,
            )
        except Exception:
            # The effect already happened; the caller is told that it is not audited.
            return False
        return True

    # -- compaction and purge

    def _running(self, tenant_id: str, workspace_id: str, declared: frozenset[str]) -> frozenset[str]:
        """Runs named by the host, within their envelope deadline, or with an open stage.

        A run past its deadline that never stored a report was abandoned and no longer counts as running.
        """
        unreported: dict[str, datetime] = {}
        if self.stores.budget is not None:
            unreported = self.stores.budget.unreported_search_runs(tenant_id=tenant_id, workspace_id=workspace_id)
        now = self.clock()
        alive = frozenset(run for run, deadline in unreported.items() if deadline > now)
        opened: frozenset[str] = frozenset()
        if self.stores.stage_records is not None:
            opened = self.stores.stage_records.open_search_run_ids(tenant_id=tenant_id, workspace_id=workspace_id)
        return declared | alive | (opened - (frozenset(unreported) - alive))

    def _unfinished_promotions(self, tenant_id: str, workspace_id: str) -> frozenset[str]:
        journal = self.stores.promotion_journal
        if journal is None:
            return frozenset()
        operations = (
            *journal.pending_operations(tenant_id=tenant_id, workspace_id=workspace_id),
            *journal.unverified_activations(tenant_id=tenant_id, workspace_id=workspace_id),
        )
        return frozenset(item.request.candidate_id for item in operations)

    def _run(
        self,
        action: AdasDataAction,
        principal: RequestIdentity,
        tenant_id: str,
        workspace_id: str,
        operation_id: str,
        active_search_run_ids: frozenset[str],
    ) -> AdasDataLifecycleReport:
        with self._authorized(action, principal, tenant_id, workspace_id, operation_id) as authorization:
            compaction = action is AdasDataAction.COMPACT
            running = active_search_run_ids
            removal: AdasArchiveRemovalReport | None = None
            try:
                running = self._running(tenant_id, workspace_id, active_search_run_ids)
                # An unreadable journal removes nothing: the archive step fails and the others are skipped.
                unfinished = self._unfinished_promotions(tenant_id, workspace_id)
                if compaction:
                    removal = self.stores.archive.compact(
                        authorization=authorization,
                        tenant_id=tenant_id,
                        workspace_id=workspace_id,
                        policy=self.retention_policy,
                        now=self.clock(),
                        protected_search_run_ids=running,
                        unfinished_promotion_candidate_ids=unfinished,
                    )
                else:
                    removal = self.stores.archive.purge_scope(
                        authorization=authorization,
                        tenant_id=tenant_id,
                        workspace_id=workspace_id,
                        protected_search_run_ids=running,
                        unfinished_promotion_candidate_ids=unfinished,
                    )
                outcomes = [
                    AdasStoreOutcome(store="archive", status=AdasStoreStatus.DONE, removed=len(removal.removed_ids))
                ]
            except Exception as error:
                outcomes = [_failed("archive", error)]

            for name, store in self._other_stores():
                if store is None:
                    outcomes.append(AdasStoreOutcome(store=name, status=AdasStoreStatus.NOT_CONFIGURED))
                elif removal is None:
                    # Held runs are unknown, so nothing else may be removed.
                    outcomes.append(AdasStoreOutcome(store=name, status=AdasStoreStatus.SKIPPED))
                else:
                    try:
                        # Read again per store: a run may have started since the previous one.
                        running |= self._running(tenant_id, workspace_id, active_search_run_ids)
                        removed = self._purge_store(name, store, authorization, removal, running)
                        outcomes.append(AdasStoreOutcome(store=name, status=AdasStoreStatus.DONE, removed=removed))
                    except Exception as error:
                        outcomes.append(_failed(name, error))

        result = tuple(outcomes)
        audited = self._completed(action, authorization.actor, tenant_id, workspace_id, operation_id, outcomes=result)
        return AdasDataLifecycleReport(
            action=action,
            operation_id=operation_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            outcomes=result,
            held_candidate_ids=() if removal is None else removal.held_ids,
            held_search_run_ids=() if removal is None else removal.held_search_run_ids,
            active_candidate_ids=() if removal is None else removal.active_candidate_ids,
            active_deployment_search_run_ids=() if removal is None else removal.active_deployment_search_run_ids,
            in_progress_search_run_ids=tuple(sorted(running)),
            completion_audited=audited,
        )

    def _other_stores(self) -> tuple[tuple[str, object | None], ...]:
        stores = self.stores
        return (
            ("stage_records", stores.stage_records),
            ("search_budgets", stores.budget),
            ("w2_records", stores.w2),
            ("trial_journal", stores.trial_journal),
            ("usage_journal", stores.usage_journal),
            ("selection_reports", stores.selection_reports),
        )

    def _purge_store(
        self,
        name: str,
        store: object,
        authorization: AdasDataAuthorization,
        removal: AdasArchiveRemovalReport,
        running: frozenset[str],
    ) -> int:
        tenant_id, workspace_id = authorization.tenant_id, authorization.workspace_id
        compaction = authorization.action is AdasDataAction.COMPACT
        held = frozenset(removal.held_search_run_ids) | frozenset(removal.active_deployment_search_run_ids) | running
        only = frozenset(removal.expired_search_run_ids) if compaction else None
        if name == "trial_journal":
            assert self.stores.trial_journal is not None
            return self.stores.trial_journal.purge_scope(
                tenant_id,
                workspace_id,
                authorization=authorization,
                held_search_run_ids=held,
                only_search_run_ids=only,
                # A running run's candidates may not be archived yet: then no trial can be attributed.
                held_candidate_ids=None if running else frozenset(removal.held_run_candidate_ids),
                only_candidate_ids=frozenset(removal.expired_candidate_ids) if compaction else None,
            )
        purge: _RunPurge = store  # type: ignore[assignment]
        return purge.purge_scope(
            tenant_id, workspace_id, authorization=authorization, held_search_run_ids=held, only_search_run_ids=only
        )


def _failed(store: str, error: Exception) -> AdasStoreOutcome:
    return AdasStoreOutcome(store=store, status=AdasStoreStatus.FAILED, error=type(error).__name__)
