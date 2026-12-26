# © Artur Czarnecki. All rights reserved.

"""Stage lifecycle adapter over the existing ADAS events and hooks (AHS-W4-01).

This module adds no event model and no hook dispatcher. It maps each stage of the canonical
adaptive lifecycle (delivery specification section 1.2) to the ``agent_design.stage.*`` members
of :class:`AgentDesignEventType`, emits :class:`AgentDesignEvent` on the existing
:class:`RuntimeEventBus`, and drives the existing :class:`AgentDesignHookDispatcher` (mandatory
stage hooks fail closed; the review hook cannot lift a failed gate). Events carry references,
never payloads.

Each stage occurrence is also written to an :class:`AdasStageRecordStore` (AHS-W2-06). The record
does not depend on the event sink: a failed emission is recorded as stopped and raised.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from intergrax.contracts.execution_identity import (
    AttemptId,
    ExecutionId,
    RunId,
    TaskId,
    mint_event_id,
)
from intergrax.contracts.execution_phase import ExecutionPhase
from intergrax.contracts.runtime_event import RuntimeEvent
from intergrax.contracts.runtime_event_type import RuntimeEventType
from intergrax.runtime.adaptive.agent_design_search.events import AgentDesignEvent, AgentDesignEventType
from intergrax.runtime.adaptive.agent_design_search.hooks import (
    AgentDesignContext,
    AgentDesignHookDispatcher,
    AgentDesignHookFailure,
    AgentDesignHookVerdict,
)
from intergrax.runtime.adaptive.agent_design_search.stage_records import (
    AdasStageProtocol,
    AdasStageRecord,
    AdasStageRecordStore,
    AdasStageStatus,
    references_digest,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus

_REASON = re.compile(r"[a-z0-9_.\-]{1,64}")
_REFERENCE = re.compile(r"[A-Za-z0-9_.:\-/]{1,200}")
SAFE_INVALID_REASON = "invalid_reason_code"
EVENT_KIND_PREFIX = "platform.adaptive."
EVENT_NOT_EMITTED_REASON = "stage_event_not_emitted"
PROTOCOL_OFF_REASON = "protocol_experience_retrieval_off"


class AdasStage(StrEnum):
    """Stages of the canonical adaptive lifecycle, delivery specification section 1.2."""

    BASELINE_RESOLUTION = "baseline_resolution"
    EXPERIENCE_RETRIEVAL = "experience_retrieval"
    BASELINE_EXECUTION = "baseline_execution"
    DIAGNOSIS = "diagnosis"
    CANDIDATE_PROPOSAL = "candidate_proposal"
    CANDIDATE_VALIDATION = "candidate_validation"
    EXPERIMENTAL_EXECUTION = "experimental_execution"
    EVALUATION = "evaluation"
    COMPOSITION = "composition"
    COMPOSITE_REEVALUATION = "composite_reevaluation"
    SELECTION = "selection"
    EVIDENCE_ARCHIVAL = "evidence_archival"
    EXPERIENCE_QUALIFICATION = "experience_qualification"
    EXPERIENCE_PUBLICATION = "experience_publication"
    PROMOTION = "promotion"
    VERIFICATION_AND_ROLLBACK = "verification_and_rollback"


STAGE_PHASE: dict[AdasStage, ExecutionPhase] = {
    AdasStage.BASELINE_RESOLUTION: ExecutionPhase.AGENT_SELECTION,
    AdasStage.EXPERIENCE_RETRIEVAL: ExecutionPhase.CONTEXT_BUILDING,
    AdasStage.BASELINE_EXECUTION: ExecutionPhase.STEP_EXECUTION,
    AdasStage.DIAGNOSIS: ExecutionPhase.CLASSIFICATION,
    AdasStage.CANDIDATE_PROPOSAL: ExecutionPhase.PLANNING,
    AdasStage.CANDIDATE_VALIDATION: ExecutionPhase.VALIDATION,
    AdasStage.EXPERIMENTAL_EXECUTION: ExecutionPhase.STEP_EXECUTION,
    AdasStage.EVALUATION: ExecutionPhase.VALIDATION,
    AdasStage.COMPOSITION: ExecutionPhase.PLANNING,
    AdasStage.COMPOSITE_REEVALUATION: ExecutionPhase.VALIDATION,
    AdasStage.SELECTION: ExecutionPhase.AGENT_SELECTION,
    AdasStage.EVIDENCE_ARCHIVAL: ExecutionPhase.TRACE_PERSISTENCE,
    AdasStage.EXPERIENCE_QUALIFICATION: ExecutionPhase.VALIDATION,
    AdasStage.EXPERIENCE_PUBLICATION: ExecutionPhase.FINALIZATION,
    AdasStage.PROMOTION: ExecutionPhase.HUMAN_APPROVAL,
    AdasStage.VERIFICATION_AND_ROLLBACK: ExecutionPhase.COMPLETION,
}


def stage_event_type(stage: AdasStage, status: str) -> AgentDesignEventType:
    """The catalogue member ``agent_design.stage.<stage>.<status>`` (started, completed, stopped)."""
    return AgentDesignEventType(f"agent_design.stage.{stage.value}.{status}")


def _phase_for(event_type: AgentDesignEventType) -> ExecutionPhase:
    parts = event_type.value.split(".")
    if len(parts) == 4 and parts[1] == "stage":
        return STAGE_PHASE[AdasStage(parts[2])]
    return ExecutionPhase.FINALIZATION


class AdasStageEventError(RuntimeError):
    """A stage event could not be emitted or carried an invalid code; the stage fails closed."""


class AdasStageEventSink(Protocol):
    def emit(self, event: AgentDesignEvent) -> None: ...


@dataclass(frozen=True, slots=True)
class RuntimeBusStageEventSink:
    """Publishes ADAS events on the existing runtime event bus (no new event system)."""

    bus: RuntimeEventBus
    task_id: TaskId
    run_id: RunId
    attempt_id: AttemptId
    execution_id: ExecutionId

    def emit(self, event: AgentDesignEvent) -> None:
        runtime_event = RuntimeEvent(
            event_id=event.event_id,
            tenant_id=event.tenant_id,
            task_id=self.task_id,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
            agent_id=event.baseline_agent_id,
            event_type=RuntimeEventType.DOMAIN_SIGNAL,
            event_kind=EVENT_KIND_PREFIX + event.event_type.value,
            phase=_phase_for(event.event_type),
            payload=event.model_dump(mode="json"),
            timestamp=event.timestamp,
            correlation_id=event.correlation_id,
        )
        self.bus.record(runtime_event, tenant_id=event.tenant_id)


@dataclass(frozen=True, slots=True)
class StageWorkResult:
    """What the stage work reports: whether its gate passed, and output references."""

    gate_passed: bool
    output_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StageOutcome:
    stage: AdasStage
    verdict: AgentDesignHookVerdict
    reason_code: str | None
    work_ran: bool
    override_ignored: bool = False
    failures: tuple[AgentDesignHookFailure, ...] = ()
    # The exception the stage work raised, for the caller to classify; never recorded or emitted.
    error: Exception | None = field(default=None, repr=False, compare=False)

    @property
    def proceeded(self) -> bool:
        return self.verdict is AgentDesignHookVerdict.PROCEED


class AdasStageRunner:
    """Per stage: started record and event, mandatory stage hooks, work, review, terminal record and event."""

    def __init__(
        self,
        sink: AdasStageEventSink,
        dispatcher: AgentDesignHookDispatcher,
        *,
        records: AdasStageRecordStore,
        baseline_agent_id: str,
        actor: str,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._sink = sink
        self._dispatcher = dispatcher
        self._records = records
        self._baseline_agent_id = baseline_agent_id
        self._actor = actor
        self._clock = clock

    def run_stage(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        *,
        input_refs: Sequence[str] = (),
        candidate_id: str | None = None,
        work: Callable[[], StageWorkResult],
    ) -> StageOutcome:
        refs = tuple(input_refs)
        opened = self._open(stage, context, candidate_id, refs)
        early = self._gate_start(stage, context, opened, refs)
        if early is not None:
            return early
        try:
            result: object = work()
        except Exception as error:
            return self._work_failed(stage, context, opened, refs, error)
        except BaseException:
            self._cancelled(stage, context, opened, refs)
            raise
        return self._finish(stage, context, opened, refs, result)

    async def arun_stage(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        *,
        input_refs: Sequence[str] = (),
        candidate_id: str | None = None,
        work: Callable[[], Awaitable[StageWorkResult]],
    ) -> StageOutcome:
        refs = tuple(input_refs)
        opened = self._open(stage, context, candidate_id, refs)
        early = self._gate_start(stage, context, opened, refs)
        if early is not None:
            return early
        try:
            result: object = await work()
        except Exception as error:
            return self._work_failed(stage, context, opened, refs, error)
        except BaseException:
            self._cancelled(stage, context, opened, refs)
            raise
        return self._finish(stage, context, opened, refs, result)

    def skip_stage(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        *,
        reason_code: str,
        candidate_id: str | None = None,
        input_refs: Sequence[str] = (),
    ) -> StageOutcome:
        """Record a stage the search does not perform: started, then stopped with a bounded reason."""
        refs = tuple(input_refs)
        opened = self._open(stage, context, candidate_id, refs)
        return self._stop(
            stage,
            context,
            opened,
            refs,
            AgentDesignHookVerdict.STOP,
            reason_code,
            False,
            (),
            status=AdasStageStatus.SKIPPED,
        )

    def disable_experience_retrieval(self, context: AgentDesignContext, protocol: AdasStageProtocol) -> StageOutcome:
        """Record that the protocol switches experience retrieval off; refused when the protocol has it on."""
        if protocol.experience_retrieval_enabled:
            raise ValueError("the protocol does not switch experience retrieval off")
        stage = AdasStage.EXPERIENCE_RETRIEVAL
        refs = (protocol.protocol_ref,)
        opened = self._open(stage, context, None, refs, input_digest=protocol.digest())
        return self._stop(
            stage,
            context,
            opened,
            refs,
            AgentDesignHookVerdict.STOP,
            PROTOCOL_OFF_REASON,
            False,
            (),
            status=AdasStageStatus.DISABLED,
        )

    def _open(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        candidate_id: str | None,
        refs: tuple[str, ...],
        *,
        input_digest: str | None = None,
    ) -> AdasStageRecord:
        earlier = self._records.records(
            tenant_id=context.tenant_id,
            workspace_id=context.workspace_id,
            search_run_id=context.search_run_id,
        )
        opened = AdasStageRecord(
            search_run_id=context.search_run_id,
            tenant_id=context.tenant_id,
            workspace_id=context.workspace_id,
            objective_id=context.objective_id,
            stage=stage.value,
            candidate_id=candidate_id,
            occurrence=sum(
                1
                for item in earlier
                if item.status is AdasStageStatus.STARTED
                and item.stage == stage.value
                and item.candidate_id == candidate_id
            ),
            status=AdasStageStatus.STARTED,
            input_digest=input_digest or references_digest(refs),
            started_at=self._clock(),
        )
        self._records.append(opened)
        try:
            self._emit(stage, "started", context, candidate_id, refs, None)
        except AdasStageEventError:
            self._record_end(opened, AdasStageStatus.STOPPED, EVENT_NOT_EMITTED_REASON, None)
            raise
        return opened

    def _gate_start(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        opened: AdasStageRecord,
        refs: tuple[str, ...],
    ) -> StageOutcome | None:
        started = self._dispatcher.stage_started(stage.value, context, refs)
        if started.verdict is AgentDesignHookVerdict.PROCEED:
            return None
        return self._stop(
            stage, context, opened, refs, started.verdict, _code(started.failures), False, started.failures
        )

    def _work_failed(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        opened: AdasStageRecord,
        refs: tuple[str, ...],
        error: Exception | None,
    ) -> StageOutcome:
        return self._stop(
            stage, context, opened, refs, AgentDesignHookVerdict.STOP, "stage_work_failed", True, (), error=error
        )

    def _cancelled(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        opened: AdasStageRecord,
        refs: tuple[str, ...],
    ) -> None:
        # The record is written even when the event cannot be; the cancellation itself propagates.
        with contextlib.suppress(AdasStageEventError):
            self._stop(stage, context, opened, refs, AgentDesignHookVerdict.STOP, "cancelled", True, ())

    def _finish(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        opened: AdasStageRecord,
        refs: tuple[str, ...],
        result: object,
    ) -> StageOutcome:
        if (
            not isinstance(result, StageWorkResult)
            or type(result.gate_passed) is not bool
            or any(not isinstance(item, str) or not _REFERENCE.fullmatch(item) for item in result.output_refs)
        ):
            return self._work_failed(stage, context, opened, refs, None)
        output_refs = tuple(result.output_refs)
        output_digest = references_digest(output_refs)
        all_refs = refs + output_refs
        review = self._dispatcher.review_stage(stage.value, context, all_refs, gate_passed=result.gate_passed)
        ignored = any(item.reason_code == "override_cannot_bypass_gate" for item in review.failures)
        if review.verdict is not AgentDesignHookVerdict.PROCEED:
            reason = _code(review.failures) if review.failures else "gate_failed"
            return self._stop(
                stage,
                context,
                opened,
                all_refs,
                review.verdict,
                reason,
                True,
                review.failures,
                ignored,
                output_digest=output_digest,
            )
        self._close(stage, context, opened, all_refs, AdasStageStatus.COMPLETED, None, output_digest)
        return StageOutcome(stage, AgentDesignHookVerdict.PROCEED, None, True, failures=review.failures)

    def _stop(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        opened: AdasStageRecord,
        refs: tuple[str, ...],
        verdict: AgentDesignHookVerdict,
        reason: str,
        work_ran: bool,
        failures: tuple[AgentDesignHookFailure, ...],
        override_ignored: bool = False,
        *,
        status: AdasStageStatus = AdasStageStatus.STOPPED,
        output_digest: str | None = None,
        error: Exception | None = None,
    ) -> StageOutcome:
        valid = bool(_REASON.fullmatch(reason))
        safe_reason = reason if valid else SAFE_INVALID_REASON
        self._close(stage, context, opened, refs, status, safe_reason, output_digest)
        if not valid:
            raise AdasStageEventError("invalid reason code; stopped event emitted with a safe code")
        return StageOutcome(stage, verdict, reason, work_ran, override_ignored, failures, error)

    def _close(
        self,
        stage: AdasStage,
        context: AgentDesignContext,
        opened: AdasStageRecord,
        refs: tuple[str, ...],
        status: AdasStageStatus,
        reason: str | None,
        output_digest: str | None,
    ) -> None:
        event_status = "completed" if status is AdasStageStatus.COMPLETED else "stopped"
        try:
            self._emit(stage, event_status, context, opened.candidate_id, refs, reason)
        except AdasStageEventError:
            # A stage whose outcome was not announced never counts as performed.
            if status in (AdasStageStatus.COMPLETED, AdasStageStatus.DISABLED):
                status, reason = AdasStageStatus.STOPPED, EVENT_NOT_EMITTED_REASON
            self._record_end(opened, status, reason, output_digest)
            raise
        self._record_end(opened, status, reason, output_digest)

    def _record_end(
        self,
        opened: AdasStageRecord,
        status: AdasStageStatus,
        reason: str | None,
        output_digest: str | None,
    ) -> None:
        self._records.append(
            opened.model_copy(
                update={
                    "status": status,
                    "reason_code": reason,
                    "output_digest": output_digest,
                    "finished_at": self._clock(),
                }
            )
        )

    def _emit(
        self,
        stage: AdasStage,
        status: str,
        context: AgentDesignContext,
        candidate_id: str | None,
        refs: tuple[str, ...],
        reason: str | None,
    ) -> None:
        try:
            event = AgentDesignEvent(
                event_type=stage_event_type(stage, status),
                event_id=mint_event_id(),
                timestamp=self._clock(),
                tenant_id=context.tenant_id,
                objective_id=context.objective_id,
                search_run_id=context.search_run_id,
                candidate_id=candidate_id,
                baseline_agent_id=self._baseline_agent_id,
                task_class=context.task_class,
                correlation_id=context.correlation_id,
                trace_id=context.trace_id,
                actor=self._actor,
                references=refs,
                reason_code=reason,
            )
            self._sink.emit(event)
        except Exception as error:
            raise AdasStageEventError(f"stage event not emitted: {stage.value}.{status}") from error


def _code(failures: tuple[AgentDesignHookFailure, ...]) -> str:
    return failures[-1].reason_code if failures else "stage_stopped"
