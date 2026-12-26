# © Artur Czarnecki. All rights reserved.

"""
Feed independently verified goal outcomes into the AHI signal intake (IIS-W7-01).

The signal is advisory input of adaptation proposals. Nothing here changes a profile, promotes a
version or grants a permission, and no failure reaches the run.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256

from intergrax.applications._shared.adaptive_wiring import ApplicationAdaptiveWiring
from intergrax.contracts.decision_identity import DecisionExecutionLineage
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.signal_collector import SignalAssemblyInput, SignalCollector
from intergrax.runtime.metrics.export import RunMetricsExport
from intergrax.runtime.nexus.orchestration.goal_completion import (
    CriterionStatus,
    EvidenceRefusal,
    GoalCompletionProjection,
    GoalProjectionRequest,
    VerifiedGoalEvidence,
    project_goal_completion,
)
from intergrax.runtime.nexus.planning.plan_revision import (
    PLAN_REVISION_CONTEXT_METADATA_KEY,
    PlanRevisionContext,
)
from intergrax.runtime.task.task import Task, TaskResult, TaskState

_LOGGER = logging.getLogger(__name__)
_SIGNAL_ID_PREFIX = "sig_verified_"


class FeedRefusal(StrEnum):
    UNVERIFIED = "unverified"
    INCOMPLETE = "incomplete"
    SELF_VERIFIED = "self_verified"
    REVOKED = "revoked"
    CROSS_TENANT = "cross_tenant"
    FOREIGN_RUN = "foreign_run"
    MEASUREMENTS_UNKNOWN = "measurements_unknown"
    ALREADY_FED = "already_fed"
    INTAKE_FAILED = "intake_failed"


@dataclass(frozen=True, slots=True)
class VerifiedOutcomeProvenance:
    tenant_id: str
    task_id: str
    run_id: str
    attempt_id: str
    execution_id: str
    goal_id: str
    goal_revision: int
    goal_digest: str
    plan_id: str | None
    plan_revision: int | None
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VerifiedOutcomeFeedResult:
    """``signal_id`` is set when the outcome was fed now, ``refusal`` otherwise."""

    signal_id: str | None = None
    refusal: FeedRefusal | None = None
    provenance: VerifiedOutcomeProvenance | None = None


class VerifiedOutcomeFeed:
    """One tenant's feed into the AHI signal intake."""

    def __init__(self, collector: SignalCollector, *, tenant_id: str) -> None:
        if not tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        self._collector = collector
        self._tenant_id = tenant_id

    def feed(
        self,
        *,
        task: Task,
        result: TaskResult,
        goal_request: GoalProjectionRequest,
        execution: DecisionExecutionLineage,
        run_metrics: RunMetricsExport | None,
        run_budget: RunBudget | None = None,
    ) -> VerifiedOutcomeFeedResult:
        """
        Offer the outcome of one finished run; never raises.

        ``execution`` is the lineage the runtime recorded for this run, not one taken from the
        evidence.
        """
        try:
            outcome = self._feed(
                task=task,
                result=result,
                goal_request=goal_request,
                execution=execution,
                run_metrics=run_metrics,
                run_budget=run_budget,
            )
        except Exception:
            _LOGGER.exception("verified outcome feed failed for task %s", task.task_id)
            return VerifiedOutcomeFeedResult(refusal=FeedRefusal.INTAKE_FAILED)
        if outcome.refusal is None:
            _LOGGER.info("verified outcome fed as %s: %s", outcome.signal_id, outcome.provenance)
        else:
            _LOGGER.warning("verified outcome of task %s refused: %s", task.task_id, outcome.refusal.value)
        return outcome

    def _feed(
        self,
        *,
        task: Task,
        result: TaskResult,
        goal_request: GoalProjectionRequest,
        execution: DecisionExecutionLineage,
        run_metrics: RunMetricsExport | None,
        run_budget: RunBudget | None,
    ) -> VerifiedOutcomeFeedResult:
        goal = goal_request.goal
        if task.tenant_id != self._tenant_id or goal.tenant_id != task.tenant_id:
            return _refused(FeedRefusal.CROSS_TENANT)
        if (
            result.task_id != task.task_id
            or execution.task_id != task.task_id
            or result.run_id != execution.run_id
            or execution.execution_id is None
        ):
            return _refused(FeedRefusal.FOREIGN_RUN)
        if result.state is not TaskState.COMPLETED:
            return _refused(FeedRefusal.INCOMPLETE)
        if task.accepted_goal_ref is None or not isinstance(goal_request.evidence, VerifiedGoalEvidence):
            return _refused(FeedRefusal.UNVERIFIED)
        if task.accepted_goal_ref != goal_request.goal_ref:
            return _refused(FeedRefusal.REVOKED)

        projection = project_goal_completion(
            goal=goal,
            goal_ref=goal_request.goal_ref,
            tenant_id=task.tenant_id,
            execution=execution,
            execution_state=result.state,
            evidence=goal_request.evidence.read(goal_ref=goal_request.goal_ref, execution=execution),
        )
        refusal = _verification_refusal(projection)
        if refusal is not None:
            return _refused(refusal)

        if run_metrics is not None:
            if run_metrics.tenant_id != task.tenant_id:
                return _refused(FeedRefusal.CROSS_TENANT)
            if run_metrics.run_id != result.run_id:
                return _refused(FeedRefusal.FOREIGN_RUN)
        # The intake has no "unknown" value: a missing measurement would be stored as zero.
        if (
            run_metrics is None
            or run_metrics.behavioral is None
            or run_metrics.total_tokens is None
            or (run_metrics.cost is None and (run_budget is None or not run_budget.max_total_tokens))
        ):
            return _refused(FeedRefusal.MEASUREMENTS_UNKNOWN)

        provenance = _provenance(task, projection)
        summary = result.summary
        signal = self._collector.assemble_signal(
            SignalAssemblyInput(
                run_id=provenance.run_id,
                tenant_id=task.tenant_id,
                application_id=self._collector.application_id,
                agent_id=result.agent_id or task.agent_id or "unknown",
                task_class=str(task.classification or task.context.capability or result.agent_id or "unknown"),
                validation_passed=True,
                run_metrics=run_metrics,
                run_budget=run_budget,
                hitl_interventions=max(len(summary.escalation_chain), summary.escalation_level),
            )
        )
        signal = signal.model_copy(update={"signal_id": _signal_id(provenance, self._collector.application_id)})
        try:
            self._collector.store.append(signal)
        except sqlite3.IntegrityError:
            return VerifiedOutcomeFeedResult(refusal=FeedRefusal.ALREADY_FED, provenance=provenance)
        return VerifiedOutcomeFeedResult(signal_id=signal.signal_id, provenance=provenance)


def wire_verified_outcome_feed(wiring: ApplicationAdaptiveWiring, *, tenant_id: str) -> VerifiedOutcomeFeed | None:
    """The feed of a host with adaptation enabled for ``tenant_id``; ``None`` otherwise."""
    if wiring.signal_collector is None:
        return None
    return VerifiedOutcomeFeed(wiring.signal_collector, tenant_id=tenant_id)


def _refused(refusal: FeedRefusal) -> VerifiedOutcomeFeedResult:
    return VerifiedOutcomeFeedResult(refusal=refusal)


def _verification_refusal(projection: GoalCompletionProjection) -> FeedRefusal | None:
    reasons = {item.reason for item in projection.unattributed}
    for criterion in projection.criteria:
        reasons.update(item.reason for item in criterion.refused)
    if EvidenceRefusal.FOREIGN_TENANT in reasons:
        return FeedRefusal.CROSS_TENANT
    mandatory = [item for item in projection.criteria if item.mandatory]
    # A goal without mandatory criteria is complete by default, which verifies nothing.
    if projection.verified and mandatory:
        return None
    if EvidenceRefusal.SELF_VERIFICATION in reasons:
        return FeedRefusal.SELF_VERIFIED
    if reasons & {EvidenceRefusal.SUPERSEDED, EvidenceRefusal.STALE_REVISION}:
        return FeedRefusal.REVOKED
    if any(item.status is CriterionStatus.SATISFIED for item in mandatory):
        return FeedRefusal.INCOMPLETE
    return FeedRefusal.UNVERIFIED


def _provenance(task: Task, projection: GoalCompletionProjection) -> VerifiedOutcomeProvenance:
    context = PlanRevisionContext.from_metadata(task.metadata.get(PLAN_REVISION_CONTEXT_METADATA_KEY))
    execution = projection.execution
    return VerifiedOutcomeProvenance(
        tenant_id=projection.tenant_id,
        task_id=str(execution.task_id),
        run_id=str(execution.run_id),
        attempt_id=str(execution.attempt_id),
        execution_id=str(execution.execution_id),
        goal_id=str(projection.goal_ref.goal_id),
        goal_revision=projection.goal_ref.revision,
        goal_digest=projection.goal_ref.digest,
        plan_id=None if context is None else context.plan.plan_id,
        plan_revision=None if context is None else context.plan.revision,
        evidence_refs=tuple(sorted({ref for item in projection.criteria for ref in item.evidence_refs})),
    )


def _signal_id(provenance: VerifiedOutcomeProvenance, application_id: str) -> str:
    """One outcome per accepted goal revision of a task; a resumed run keeps the same id."""
    key = [
        provenance.tenant_id,
        application_id,
        provenance.task_id,
        provenance.goal_id,
        provenance.goal_revision,
    ]
    return _SIGNAL_ID_PREFIX + sha256(json.dumps(key).encode("utf-8")).hexdigest()
