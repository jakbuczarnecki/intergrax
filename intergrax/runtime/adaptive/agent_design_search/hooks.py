# © Artur Czarnecki. All rights reserved.

"""Controlled ADAS extension points (AHI-ADAS-50, architecture section 16).

A hook can reject, stop or enrich a draft. It can never grant: the dispatcher only
returns a verdict that is at least as restrictive as the gate result it was given,
and every hook receives its own copy of the caller's objects.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, field_validator

from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateDraft,
    AgentCandidateEvaluationResult,
    AgentCandidateRecord,
    adas_json_to_plain,
)
from intergrax.runtime.adaptive.agent_design_search.promotion_contracts import (
    AgentCandidatePromotionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.static_gate import StaticGateDecision

_REASON_CODE = re.compile(r"[a-z0-9_.\-]{1,64}")

# A hook may enrich a draft, never move it to another identity, scope or lineage.
_PROTECTED_DRAFT_FIELDS = frozenset(
    {
        "candidate_id",
        "objective_id",
        "search_run_id",
        "tenant_id",
        "workspace_id",
        "parent_candidate_id",
        "lineage_id",
        "generated_by",
        "generation_strategy",
        "baseline",
        "created_at",
    }
)


class AgentDesignContext(BaseModel):
    """Search identity and scope visible to search-level hook points."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant_id: str
    workspace_id: str
    objective_id: str
    search_run_id: str
    task_class: str
    correlation_id: str
    trace_id: str

    @field_validator("*")
    @classmethod
    def _identifiers(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("identifier must not be blank")
        return normalized


class AgentDesignHook(Protocol):
    def on_search_started(self, context: AgentDesignContext) -> None: ...
    def on_candidate_generated(self, draft: AgentCandidateDraft) -> AgentCandidateDraft: ...
    def on_candidate_scaffolded(self, draft: AgentCandidateDraft) -> None: ...
    def on_static_gate_completed(self, result: StaticGateDecision) -> None: ...
    def on_evaluation_started(self, candidate_id: str) -> None: ...
    def on_evaluation_completed(self, result: AgentCandidateEvaluationResult) -> None: ...
    def on_candidate_archived(self, record: AgentCandidateRecord) -> None: ...
    def on_candidate_ranked(self, record: AgentCandidateRecord) -> None: ...
    def on_promotion_requested(self, request: AgentCandidatePromotionRequest) -> None: ...
    def should_stop(self, context: AgentDesignContext) -> bool: ...


class HumanReviewDecision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    DEFER = "defer"


@runtime_checkable
class AgentDesignStageHook(Protocol):
    """Optional stage point (section 1.2). Raise ``AgentDesignHookRejection`` to refuse the stage.

    ``references`` are ids and digests only.
    """

    def on_stage(self, stage: str, context: AgentDesignContext, references: tuple[str, ...]) -> None: ...


@runtime_checkable
class AgentDesignReviewHook(Protocol):
    """Operator override or human review. It can approve, reject or defer; it can never grant."""

    def review_stage(
        self, stage: str, context: AgentDesignContext, references: tuple[str, ...]
    ) -> HumanReviewDecision: ...


class AgentDesignHookRejection(Exception):  # noqa: N818 - a deliberate decision, not a fault
    """Raised by a hook to reject a candidate (or stop at a search-level point).

    Only a short reason code is accepted, so no free text reaches failure records.
    """

    def __init__(self, reason_code: str) -> None:
        if not _REASON_CODE.fullmatch(reason_code):
            raise ValueError("reason_code must match [a-z0-9_.-]{1,64}")
        super().__init__(reason_code)
        self.reason_code = reason_code


class AgentDesignHookPoint(StrEnum):
    SEARCH_STARTED = "on_search_started"
    CANDIDATE_GENERATED = "on_candidate_generated"
    CANDIDATE_SCAFFOLDED = "on_candidate_scaffolded"
    STATIC_GATE_COMPLETED = "on_static_gate_completed"
    EVALUATION_STARTED = "on_evaluation_started"
    EVALUATION_COMPLETED = "on_evaluation_completed"
    CANDIDATE_ARCHIVED = "on_candidate_archived"
    CANDIDATE_RANKED = "on_candidate_ranked"
    PROMOTION_REQUESTED = "on_promotion_requested"
    SHOULD_STOP = "should_stop"
    STAGE = "on_stage"
    REVIEW = "review_stage"


class AgentDesignHookVerdict(StrEnum):
    PROCEED = "proceed"
    REJECT = "reject"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class AgentDesignHookFailure:
    """A hook rejection or fault; never carries exception text or a traceback."""

    hook: str
    hook_point: AgentDesignHookPoint
    error_type: str
    message: str
    reason_code: str = "hook_fault"


@dataclass(frozen=True, slots=True)
class AgentDesignHookOutcome:
    verdict: AgentDesignHookVerdict
    failures: tuple[AgentDesignHookFailure, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentDesignDraftOutcome:
    """``draft`` is present only when the verdict is ``PROCEED``."""

    verdict: AgentDesignHookVerdict
    draft: AgentCandidateDraft | None
    failures: tuple[AgentDesignHookFailure, ...] = ()


class _HookContractViolation(Exception):  # noqa: N818
    """A hook returned something its hook point does not allow."""


def _copy[ModelT: BaseModel](model: ModelT) -> ModelT:
    return type(model).model_validate_json(model.model_dump_json())


def _copy_gate_decision(result: StaticGateDecision) -> StaticGateDecision:
    evidence = result.rejection_evidence
    return StaticGateDecision(
        passed=result.passed,
        reason=result.reason,
        rule_ids=tuple(result.rule_ids),
        rejection_evidence=None if evidence is None else adas_json_to_plain(evidence),
    )


def _failure(hook: AgentDesignHook, point: AgentDesignHookPoint, error: Exception) -> AgentDesignHookFailure:
    reason_code = "hook_fault"
    if isinstance(error, AgentDesignHookRejection):
        message = f"hook rejected: {error.reason_code}"
        reason_code = error.reason_code
    elif isinstance(error, _HookContractViolation):
        message = str(error)
        reason_code = "hook_contract_violation"
    else:
        message = "hook raised an exception"
    return AgentDesignHookFailure(
        hook=type(hook).__name__,
        hook_point=point,
        error_type=type(error).__name__,
        message=message,
        reason_code=reason_code,
    )


def _require_none(returned: object) -> None:
    # An async hook returns a coroutine that never ran; that must not read as success.
    if returned is not None:
        raise _HookContractViolation("hook point does not accept a return value")


class AgentDesignHookDispatcher:
    """Calls hooks in registration order and stops at the first rejection or fault."""

    def __init__(
        self,
        hooks: Sequence[AgentDesignHook] = (),
        *,
        advisory_hooks: Sequence[object] = (),
        mandatory_stages: frozenset[str] = frozenset(),
        review_stages: frozenset[str] = frozenset(),
    ) -> None:
        """``hooks`` are mandatory: a fault, rejection or bad answer fails closed. ``advisory_hooks``
        implementing the stage point are recorded but never stop a stage. A stage in
        ``mandatory_stages`` needs a mandatory stage hook; one in ``review_stages`` needs a reviewer.
        """
        self._hooks: tuple[AgentDesignHook, ...] = tuple(hooks)
        self._advisory: tuple[object, ...] = tuple(advisory_hooks)
        self._mandatory_stages = mandatory_stages
        self._review_stages = review_stages

    def stage_started(
        self, stage: str, context: AgentDesignContext, references: tuple[str, ...] = ()
    ) -> AgentDesignHookOutcome:
        """Stage point. The first mandatory failure stops the stage; advisory faults are recorded."""
        point = AgentDesignHookPoint.STAGE
        mandatory = [hook for hook in self._hooks if isinstance(hook, AgentDesignStageHook)]
        failures: list[AgentDesignHookFailure] = []
        if stage in self._mandatory_stages and not mandatory:
            failures.append(
                AgentDesignHookFailure(
                    hook="none",
                    hook_point=point,
                    error_type="MissingMandatoryHook",
                    message="no mandatory stage hook is registered",
                    reason_code="mandatory_hook_missing",
                )
            )
            return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.STOP, failures=tuple(failures))
        for hook in mandatory:
            try:
                _require_none(hook.on_stage(stage, _copy(context), references))
            except Exception as error:
                failures.append(_failure(hook, point, error))
                return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.STOP, failures=tuple(failures))
        for advisory in self._advisory:
            if not isinstance(advisory, AgentDesignStageHook):
                continue
            try:
                _require_none(advisory.on_stage(stage, _copy(context), references))
            except Exception as error:
                failures.append(_failure(advisory, point, error))  # type: ignore[arg-type]
        return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.PROCEED, failures=tuple(failures))

    def review_stage(
        self,
        stage: str,
        context: AgentDesignContext,
        references: tuple[str, ...] = (),
        *,
        gate_passed: bool,
    ) -> AgentDesignHookOutcome:
        """Human review. Only an approval of a passed gate proceeds; approval never lifts a failed gate."""
        point = AgentDesignHookPoint.REVIEW
        reviewers = [hook for hook in self._hooks if isinstance(hook, AgentDesignReviewHook)]
        if not reviewers:
            if stage in self._review_stages:
                failure = AgentDesignHookFailure(
                    "none", point, "MissingReviewHook", "no review hook is registered", "review_hook_missing"
                )
                return AgentDesignHookOutcome(AgentDesignHookVerdict.STOP, (failure,))
            return self._bounded_by_gate(
                AgentDesignHookOutcome(AgentDesignHookVerdict.PROCEED), gate_passed=gate_passed
            )
        failures: list[AgentDesignHookFailure] = []
        for hook in reviewers:
            try:
                decision = HumanReviewDecision(hook.review_stage(stage, _copy(context), references))
            except Exception as error:
                failures.append(_failure(hook, point, error))
                return AgentDesignHookOutcome(AgentDesignHookVerdict.STOP, tuple(failures))
            if decision is HumanReviewDecision.APPROVE:
                if gate_passed is not True:
                    failures.append(
                        AgentDesignHookFailure(
                            type(hook).__name__,
                            point,
                            "OverrideIgnored",
                            "approval cannot bypass a failed gate",
                            "override_cannot_bypass_gate",
                        )
                    )
                continue
            verdict = (
                AgentDesignHookVerdict.REJECT if decision is HumanReviewDecision.REJECT else AgentDesignHookVerdict.STOP
            )
            failures.append(
                AgentDesignHookFailure(
                    type(hook).__name__, point, "ReviewDecision", f"review {decision.value}", f"review_{decision.value}"
                )
            )
            return AgentDesignHookOutcome(verdict, tuple(failures))
        return self._bounded_by_gate(
            AgentDesignHookOutcome(AgentDesignHookVerdict.PROCEED, tuple(failures)), gate_passed=gate_passed
        )

    def _for(self, method: str) -> tuple[AgentDesignHook, ...]:
        """Hooks addressed by an existing point. A hook that only implements the stage or review
        point is skipped; any other hook missing the method still faults closed."""
        return tuple(
            hook
            for hook in self._hooks
            if hasattr(hook, method) or not isinstance(hook, (AgentDesignStageHook, AgentDesignReviewHook))
        )

    def search_started(self, context: AgentDesignContext) -> AgentDesignHookOutcome:
        return self._notify(
            AgentDesignHookPoint.SEARCH_STARTED,
            lambda hook: hook.on_search_started(_copy(context)),
            method="on_search_started",
            on_failure=AgentDesignHookVerdict.STOP,
        )

    def candidate_generated(self, draft: AgentCandidateDraft) -> AgentDesignDraftOutcome:
        point = AgentDesignHookPoint.CANDIDATE_GENERATED
        original = _copy(draft)
        current = original
        for hook in self._for("on_candidate_generated"):
            try:
                returned = hook.on_candidate_generated(_copy(current))
                if type(returned) is not type(original):
                    raise _HookContractViolation("hook did not return a candidate draft")
                enriched = _copy(returned)
                if enriched.model_dump(include=set(_PROTECTED_DRAFT_FIELDS)) != original.model_dump(
                    include=set(_PROTECTED_DRAFT_FIELDS)
                ):
                    raise _HookContractViolation("hook changed draft identity or scope")
                current = enriched
            except Exception as error:
                return AgentDesignDraftOutcome(
                    verdict=AgentDesignHookVerdict.REJECT,
                    draft=None,
                    failures=(_failure(hook, point, error),),
                )
        return AgentDesignDraftOutcome(verdict=AgentDesignHookVerdict.PROCEED, draft=current)

    def candidate_scaffolded(self, draft: AgentCandidateDraft) -> AgentDesignHookOutcome:
        return self._notify(
            AgentDesignHookPoint.CANDIDATE_SCAFFOLDED,
            lambda hook: hook.on_candidate_scaffolded(_copy(draft)),
            method="on_candidate_scaffolded",
        )

    def static_gate_completed(self, result: StaticGateDecision) -> AgentDesignHookOutcome:
        gate_passed = result.passed is True
        outcome = self._notify(
            AgentDesignHookPoint.STATIC_GATE_COMPLETED,
            lambda hook: hook.on_static_gate_completed(_copy_gate_decision(result)),
            method="on_static_gate_completed",
        )
        return self._bounded_by_gate(outcome, gate_passed=gate_passed)

    def evaluation_started(self, candidate_id: str) -> AgentDesignHookOutcome:
        return self._notify(
            AgentDesignHookPoint.EVALUATION_STARTED,
            lambda hook: hook.on_evaluation_started(candidate_id),
            method="on_evaluation_started",
        )

    def evaluation_completed(self, result: AgentCandidateEvaluationResult) -> AgentDesignHookOutcome:
        gate_passed = result.passed is True
        outcome = self._notify(
            AgentDesignHookPoint.EVALUATION_COMPLETED,
            lambda hook: hook.on_evaluation_completed(_copy(result)),
            method="on_evaluation_completed",
        )
        return self._bounded_by_gate(outcome, gate_passed=gate_passed)

    def candidate_archived(self, record: AgentCandidateRecord) -> AgentDesignHookOutcome:
        return self._notify(
            AgentDesignHookPoint.CANDIDATE_ARCHIVED,
            lambda hook: hook.on_candidate_archived(_copy(record)),
            method="on_candidate_archived",
        )

    def candidate_ranked(self, record: AgentCandidateRecord) -> AgentDesignHookOutcome:
        return self._notify(
            AgentDesignHookPoint.CANDIDATE_RANKED,
            lambda hook: hook.on_candidate_ranked(_copy(record)),
            method="on_candidate_ranked",
        )

    def promotion_requested(self, request: AgentCandidatePromotionRequest) -> AgentDesignHookOutcome:
        return self._notify(
            AgentDesignHookPoint.PROMOTION_REQUESTED,
            lambda hook: hook.on_promotion_requested(_copy(request)),
            method="on_promotion_requested",
        )

    def should_stop(self, context: AgentDesignContext) -> AgentDesignHookOutcome:
        """OR-combination of all hooks; a fault or a non-bool answer also stops."""
        point = AgentDesignHookPoint.SHOULD_STOP
        for hook in self._for("should_stop"):
            try:
                answer = hook.should_stop(_copy(context))
                if type(answer) is not bool:
                    raise _HookContractViolation("should_stop did not return a bool")
            except Exception as error:
                return AgentDesignHookOutcome(
                    verdict=AgentDesignHookVerdict.STOP,
                    failures=(_failure(hook, point, error),),
                )
            if answer:
                return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.STOP)
        return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.PROCEED)

    def _notify(
        self,
        point: AgentDesignHookPoint,
        call: Callable[[AgentDesignHook], object],
        *,
        method: str,
        on_failure: AgentDesignHookVerdict = AgentDesignHookVerdict.REJECT,
    ) -> AgentDesignHookOutcome:
        for hook in self._for(method):
            try:
                _require_none(call(hook))
            except Exception as error:
                return AgentDesignHookOutcome(verdict=on_failure, failures=(_failure(hook, point, error),))
        return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.PROCEED)

    @staticmethod
    def _bounded_by_gate(outcome: AgentDesignHookOutcome, *, gate_passed: bool) -> AgentDesignHookOutcome:
        # Only the boolean True counts as a passed gate; a truthy value never lifts a failure.
        if gate_passed is True:
            return outcome
        return AgentDesignHookOutcome(verdict=AgentDesignHookVerdict.REJECT, failures=outcome.failures)
