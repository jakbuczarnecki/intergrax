# © Artur Czarnecki. All rights reserved.

"""Stage lifecycle events and fail-closed hook dispatch (AHS-W4-01).

One event per stage transition of the canonical adaptive lifecycle (delivery specification
section 1.2), published on the existing :class:`RuntimeEventBus`. Events carry identity, scope,
baseline agent, task class and references; there is no payload field. Mandatory hooks run before
the stage work; a fault, a bad answer or a missing mandatory hook stops the stage and the work
never starts. A human-review hook can only tighten: it never turns a failed gate into a pass.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, field_validator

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
from intergrax.runtime.adaptive.agent_design_search.hooks import (
    AgentDesignHookRejection,
    AgentDesignHookVerdict,
)
from intergrax.runtime.events.event_bus import RuntimeEventBus

_REF_ID = re.compile(r"[A-Za-z0-9_.:\-/]{1,200}")
_REASON = re.compile(r"[a-z0-9_.\-]{1,64}")
_MAX_REFS = 64
EVENT_KIND_PREFIX = "platform.adaptive.agent_design.stage"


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


class AdasStageStatus(StrEnum):
    STARTED = "started"
    COMPLETED = "completed"
    STOPPED = "stopped"


class AdasStageEventError(RuntimeError):
    """A stage event could not be emitted; the stage fails closed."""


def _check_ids(values: Sequence[str]) -> None:
    for value in values:
        if not _REF_ID.fullmatch(value):
            raise ValueError("references must be short identifiers, not payloads")


class AdasStageScope(BaseModel):
    """Identity and scope of a search, repeated on every stage event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str
    workspace_id: str
    objective_id: str
    search_run_id: str
    baseline_agent_id: str
    task_class: str
    correlation_id: str
    trace_id: str
    actor: str
    candidate_id: str | None = None

    @field_validator("*")
    @classmethod
    def _identifiers(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError("identifier must not be blank")
        return normalized


class AdasStageEvent(BaseModel):
    """One stage event: identity, scope, baseline agent, task class and references only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: AdasStage
    status: AdasStageStatus
    event_id: str
    timestamp: datetime
    scope: AdasStageScope
    references: tuple[str, ...] = ()
    reason_code: str | None = None

    @field_validator("references")
    @classmethod
    def _references(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) > _MAX_REFS:
            raise ValueError("too many references")
        _check_ids(value)
        return value

    @field_validator("reason_code")
    @classmethod
    def _reason_code(cls, value: str | None) -> str | None:
        if value is not None and not _REASON.fullmatch(value):
            raise ValueError("reason_code must match [a-z0-9_.-]{1,64}")
        return value

    @field_validator("timestamp")
    @classmethod
    def _timestamp(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        return value.astimezone(UTC)

    @property
    def event_kind(self) -> str:
        return f"{EVENT_KIND_PREFIX}.{self.stage.value}.{self.status.value}"


class AdasStageEventSink(Protocol):
    def emit(self, event: AdasStageEvent) -> None: ...


@dataclass(frozen=True, slots=True)
class RuntimeBusStageEventSink:
    """Publishes stage events on the existing runtime event bus (no new event system)."""

    bus: RuntimeEventBus
    task_id: TaskId
    run_id: RunId
    attempt_id: AttemptId
    execution_id: ExecutionId

    def emit(self, event: AdasStageEvent) -> None:
        phase = ExecutionPhase.FINALIZATION
        runtime_event = RuntimeEvent(
            event_id=event.event_id,
            tenant_id=event.scope.tenant_id,
            task_id=self.task_id,
            run_id=self.run_id,
            attempt_id=self.attempt_id,
            execution_id=self.execution_id,
            agent_id=event.scope.baseline_agent_id,
            event_type=RuntimeEventType.DOMAIN_SIGNAL,
            event_kind=event.event_kind,
            phase=phase,
            payload=event.model_dump(mode="json"),
            timestamp=event.timestamp,
            correlation_id=event.scope.correlation_id,
        )
        self.bus.record(runtime_event, tenant_id=event.scope.tenant_id)


class HumanReviewDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    DEFER = "defer"


class HookInput(BaseModel):
    """What a stage hook sees: scope, stage and references, never payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: AdasStage
    scope: AdasStageScope
    references: tuple[str, ...] = ()


class StageHookResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict: AgentDesignHookVerdict
    reason_code: str | None = None


StageHook = Callable[[HookInput], StageHookResult | None]
StageReviewHook = Callable[[HookInput], HumanReviewDecision]


@dataclass(frozen=True, slots=True)
class StageHookRegistration:
    name: str
    stages: frozenset[AdasStage]
    hook: StageHook
    mandatory: bool = True


@dataclass(frozen=True, slots=True)
class StageHookFailure:
    hook: str
    stage: AdasStage
    mandatory: bool
    reason_code: str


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
    failures: tuple[StageHookFailure, ...] = ()

    @property
    def proceeded(self) -> bool:
        return self.verdict is AgentDesignHookVerdict.PROCEED


class AdasStageRunner:
    """Runs one stage: start event, mandatory hooks, work, review, completion event."""

    def __init__(
        self,
        sink: AdasStageEventSink,
        *,
        hooks: Sequence[StageHookRegistration] = (),
        mandatory_stages: frozenset[AdasStage] = frozenset(),
        review: StageReviewHook | None = None,
        review_stages: frozenset[AdasStage] = frozenset(),
    ) -> None:
        self._sink = sink
        self._hooks = tuple(hooks)
        self._mandatory_stages = mandatory_stages
        self._review = review
        self._review_stages = review_stages

    def run_stage(
        self,
        stage: AdasStage,
        scope: AdasStageScope,
        *,
        input_refs: Sequence[str] = (),
        work: Callable[[], StageWorkResult],
    ) -> StageOutcome:
        refs = tuple(input_refs)
        self._emit(stage, AdasStageStatus.STARTED, scope, refs, None)
        hook_input = HookInput(stage=stage, scope=scope, references=refs)

        failures: list[StageHookFailure] = []
        verdict, reason = self._dispatch_hooks(stage, hook_input, failures)
        if verdict is not AgentDesignHookVerdict.PROCEED:
            return self._stop(stage, scope, refs, verdict, reason, False, failures)

        try:
            result = work()
            if not isinstance(result, StageWorkResult):
                raise TypeError("stage work must return StageWorkResult")
            outputs = tuple(result.output_refs)
            _check_ids(outputs)
        except Exception:
            return self._stop(stage, scope, refs, AgentDesignHookVerdict.STOP, "stage_work_failed", True, failures)
        all_refs = refs + outputs

        if not result.gate_passed:
            ignored = False
            if stage in self._review_stages and self._review is not None:
                ignored = self._review_answer(hook_input, failures, stage) is HumanReviewDecision.APPROVE
            return self._stop(
                stage,
                scope,
                all_refs,
                AgentDesignHookVerdict.REJECT,
                "override_cannot_bypass_gate" if ignored else "gate_failed",
                True,
                failures,
                override_ignored=ignored,
            )

        if stage in self._review_stages:
            if self._review is None:
                return self._stop(
                    stage, scope, all_refs, AgentDesignHookVerdict.STOP, "review_hook_missing", True, failures
                )
            decision = self._review_answer(hook_input, failures, stage)
            if decision is not HumanReviewDecision.APPROVE:
                verdict = (
                    AgentDesignHookVerdict.REJECT
                    if decision is HumanReviewDecision.REJECT
                    else AgentDesignHookVerdict.STOP
                )
                return self._stop(stage, scope, all_refs, verdict, f"review_{decision.value}", True, failures)

        self._emit(stage, AdasStageStatus.COMPLETED, scope, all_refs, None)
        return StageOutcome(
            stage=stage,
            verdict=AgentDesignHookVerdict.PROCEED,
            reason_code=None,
            work_ran=True,
            failures=tuple(failures),
        )

    def _dispatch_hooks(
        self, stage: AdasStage, hook_input: HookInput, failures: list[StageHookFailure]
    ) -> tuple[AgentDesignHookVerdict, str | None]:
        applicable = [reg for reg in self._hooks if stage in reg.stages]
        if stage in self._mandatory_stages and not any(reg.mandatory for reg in applicable):
            failures.append(StageHookFailure("none", stage, True, "mandatory_hook_missing"))
            return AgentDesignHookVerdict.STOP, "mandatory_hook_missing"
        for reg in applicable:
            try:
                answer = reg.hook(hook_input.model_copy())
                if answer is not None and not isinstance(answer, StageHookResult):
                    raise TypeError("hook returned an unsupported answer")
            except AgentDesignHookRejection as rejection:
                failures.append(StageHookFailure(reg.name, stage, reg.mandatory, rejection.reason_code))
                if reg.mandatory:
                    return AgentDesignHookVerdict.REJECT, rejection.reason_code
                continue
            except Exception:
                failures.append(StageHookFailure(reg.name, stage, reg.mandatory, "hook_fault"))
                if reg.mandatory:
                    return AgentDesignHookVerdict.STOP, "hook_fault"
                continue
            if answer is not None and answer.verdict is not AgentDesignHookVerdict.PROCEED:
                reason_code = answer.reason_code or "hook_" + answer.verdict.value
                failures.append(StageHookFailure(reg.name, stage, reg.mandatory, reason_code))
                if reg.mandatory:
                    return answer.verdict, reason_code
        return AgentDesignHookVerdict.PROCEED, None

    def _review_answer(
        self, hook_input: HookInput, failures: list[StageHookFailure], stage: AdasStage
    ) -> HumanReviewDecision:
        assert self._review is not None
        try:
            decision = self._review(hook_input.model_copy())
            return HumanReviewDecision(decision)
        except Exception:
            failures.append(StageHookFailure("human_review", stage, True, "review_fault"))
            return HumanReviewDecision.DEFER

    def _stop(
        self,
        stage: AdasStage,
        scope: AdasStageScope,
        refs: tuple[str, ...],
        verdict: AgentDesignHookVerdict,
        reason: str | None,
        work_ran: bool,
        failures: list[StageHookFailure],
        *,
        override_ignored: bool = False,
    ) -> StageOutcome:
        self._emit(stage, AdasStageStatus.STOPPED, scope, refs, reason)
        return StageOutcome(
            stage=stage,
            verdict=verdict,
            reason_code=reason,
            work_ran=work_ran,
            override_ignored=override_ignored,
            failures=tuple(failures),
        )

    def _emit(
        self,
        stage: AdasStage,
        status: AdasStageStatus,
        scope: AdasStageScope,
        refs: tuple[str, ...],
        reason: str | None,
    ) -> None:
        event = AdasStageEvent(
            stage=stage,
            status=status,
            event_id=mint_event_id(),
            timestamp=datetime.now(UTC),
            scope=scope,
            references=refs,
            reason_code=reason,
        )
        try:
            self._sink.emit(event)
        except Exception as error:
            raise AdasStageEventError(f"stage event not emitted: {stage.value}.{status.value}") from error
