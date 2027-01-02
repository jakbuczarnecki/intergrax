# © Artur Czarnecki. All rights reserved.

"""Accounting of assessor, comparator and strategy model calls, shared by the W1 and W2 searches.

``record_drained_calls`` records what a component reports after its calls (W1 strategy and
assessor, recorded also when the strategy raises). ``ModelCallGate`` adds the hard limit: a
model-backed assessor, comparator or W2 strategy call is reserved in the accounting authority
before it is dispatched and settled there as soon as it ends, also when it raises. For a strategy
one call is one ``propose``; a strategy is model-backed when it reports or bounds model usage, and
then it must do both. The authority decides what fits and states how far that decision holds; the
gate keeps no allowance of its own.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Protocol, TypeVar, runtime_checkable

from intergrax.contracts.evaluation_contracts import EvalRevisionRef
from intergrax.runtime.adaptive.agent_design_search.blinded_comparison import BlindedSubmission
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import (
    AdasAggregateAccountingPort,
    AdasBudgetRefusal,
    AdasExperimentScope,
)
from intergrax.runtime.adaptive.agent_design_search.pairwise_comparison import (
    PairwiseAnswer,
    PairwiseAssessorPort,
)
from intergrax.runtime.adaptive.agent_design_search.rubric_assessment import (
    Rubric,
    RubricAssessorPort,
    RubricScores,
)
from intergrax.runtime.adaptive.agent_design_search.search_envelope import AdasArmCostBound
from intergrax.runtime.adaptive.agent_design_search.sqlite_aggregate_accounting import AdasAccountingRefused
from intergrax.runtime.execution.budget.aggregate_accounting import ConsumptionKind, ModelUsage

_LOGGER = logging.getLogger(__name__)
# A dispatched call whose usage nobody reported: no price exists for it, so the aggregate reads unknown.
_UNREPORTED = ModelUsage("unreported-model-usage", 0, 0)
_T = TypeVar("_T")


@runtime_checkable
class ModelUsageDrain(Protocol):
    """A strategy, assessor or comparator that reports the model calls it made."""

    def drain_model_usages(self) -> Iterable[ModelUsage]: ...


@runtime_checkable
class ModelCallTiming(Protocol):
    """A component that also reports the measured wall time of the calls it made."""

    def drain_model_wall_seconds(self) -> object: ...


@runtime_checkable
class ModelCallBound(Protocol):
    """A model-backed component that states, before a call, the most one call can consume."""

    def max_call_usage(self) -> ModelUsage: ...


@runtime_checkable
class ModelCallRecorder(Protocol):
    """An accounting that records model calls."""

    def record_model_call(self, *args: object, **kwargs: object) -> object: ...


@runtime_checkable
class ModelCallReserver(Protocol):
    """An accounting that reserves a model call before it is dispatched."""

    def reserve_model_call(self, *args: object, **kwargs: object) -> object: ...


def reserver_of(accounting: object) -> Callable[..., object] | None:
    return accounting.reserve_model_call if isinstance(accounting, ModelCallReserver) else None


def recorder_of(accounting: object) -> Callable[..., object] | None:
    return accounting.record_model_call if isinstance(accounting, ModelCallRecorder) else None


def measured_call_seconds(component: object) -> float | None:
    """The component's measured wall time of its drained calls; ``None`` when it did not measure."""
    if not isinstance(component, ModelCallTiming):
        return None
    try:
        value = component.drain_model_wall_seconds()
    except Exception:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def is_model_backed(component: object) -> bool:
    """A component that reports or bounds model usage; a model-free one does neither."""
    return isinstance(component, ModelUsageDrain | ModelCallBound)


class ModelCallRefused(RuntimeError):
    """The call was not dispatched: its reservation does not fit or cannot be established."""


class ModelCallGate:
    """Admission, dispatch and record of the model calls of one search."""

    def __init__(
        self,
        *,
        accounting: AdasAggregateAccountingPort,
        scope: AdasExperimentScope,
        search_run_id: str,
        cost_bound: AdasArmCostBound | None,
        clock: Callable[[], datetime],
    ) -> None:
        self._accounting = accounting
        self._scope = scope
        self._search_run_id = search_run_id
        self._cost_bound = cost_bound
        self._clock = clock
        self._calls = itertools.count(1)
        # The first reason a search may not rest on its model calls; None while all were admitted and recorded.
        self.refusal: str | None = None
        self.incomplete: str | None = None

    def assessor(self, port: RubricAssessorPort) -> RubricAssessorPort:
        return _GatedAssessor(self, port) if is_model_backed(port) else port

    def comparator(self, port: PairwiseAssessorPort) -> PairwiseAssessorPort:
        # A port without a pairwise method stays as it is, so the comparator reports it unsupported.
        return _GatedComparator(self, port) if isinstance(port, PairwiseAssessorPort) else port

    def call(self, component: object, kind: ConsumptionKind, dispatch: Callable[[], _T]) -> _T:
        """Reserve one call, dispatch it and settle it with what it used."""
        call_id = self._call_id(kind)
        record = self._reserve(component, call_id, kind)
        answer: list[_T] = []
        try:
            answer.append(dispatch())
        finally:
            reported = answer[0].usage if answer and isinstance(answer[0], PairwiseAnswer) else None
            self._record(record, component, call_id, kind, reported)
        return answer[0]

    def unreserved(self, usage: ModelUsage, kind: ConsumptionKind) -> None:
        """A component declared model free reported usage: record it and distrust the search."""
        self.incomplete = self.incomplete or "model call without a reservation"
        record = recorder_of(self._accounting)
        if record is None:
            return
        try:
            record(self._scope, self._call_id(kind), kind, (usage,), wall_seconds=None)
        except Exception as exc:
            _LOGGER.warning("ADAS model call accounting failed: %s", type(exc).__name__)

    def _call_id(self, kind: ConsumptionKind) -> str:
        return f"{self._search_run_id}:{kind.value}:{next(self._calls)}"

    def _refuse(self, reason: str) -> ModelCallRefused:
        self.refusal = self.refusal or reason
        return ModelCallRefused(reason)

    def _reserve(self, component: object, call_id: str, kind: ConsumptionKind) -> Callable[..., object]:
        if self.incomplete is not None:
            raise self._refuse("accounting_unreliable")
        record = recorder_of(self._accounting)
        reserve = reserver_of(self._accounting)
        if record is None or reserve is None:
            raise self._refuse("accounting_cannot_record_model_calls")
        if not isinstance(component, ModelCallBound) or not isinstance(component, ModelUsageDrain):
            raise self._refuse("model_call_bound_undeclared")
        try:
            bound = component.max_call_usage()
            # Usage left over from an earlier use of the component is not this search's to hide.
            leftover = tuple(component.drain_model_usages())
        except Exception as exc:
            raise self._refuse(f"accounting_unreadable:{type(exc).__name__}") from exc
        if leftover:
            self.incomplete = "usage reported outside an admitted call"
            raise self._refuse("accounting_unreliable")
        routes = None if self._cost_bound is None else self._cost_bound.priced_routes()
        per_token = None if self._cost_bound is None else self._cost_bound.max_cost_per_token()
        if per_token is None or routes is None or (bound.provider, bound.model_id) not in routes:
            raise self._refuse("model_call_cost_unknown")
        try:
            reserve(
                self._scope,
                call_id,
                kind,
                tokens=bound.tokens,
                monetary=bound.tokens * per_token,
                now=self._clock(),
            )
        except AdasAccountingRefused as exc:
            unreadable = (AdasBudgetRefusal.ACCOUNTING_UNKNOWN, AdasBudgetRefusal.ACCOUNTING_UNAVAILABLE)
            raise self._refuse("accounting_unreliable" if exc.refusal in unreadable else "budget_exhausted") from exc
        except Exception as exc:
            raise self._refuse(f"accounting_unreadable:{type(exc).__name__}") from exc
        return record

    def _record(
        self,
        record: Callable[..., object],
        component: object,
        call_id: str,
        kind: ConsumptionKind,
        reported: ModelUsage | None,
    ) -> None:
        try:
            usages = () if reported is None else (reported,)
            if isinstance(component, ModelUsageDrain):
                usages += tuple(component.drain_model_usages())
        except Exception as exc:
            _LOGGER.warning("ADAS model usage not reported: %s", type(exc).__name__)
            usages = ()
        if not usages:
            self.incomplete = self.incomplete or "a dispatched model call reported no usage"
            usages = (_UNREPORTED,)
        try:
            record(
                self._scope,
                call_id,
                kind,
                usages,
                wall_seconds=measured_call_seconds(component),
            )
        except Exception as exc:
            _LOGGER.warning("ADAS model call accounting failed: %s", type(exc).__name__)
            self.incomplete = self.incomplete or f"model call not recorded: {type(exc).__name__}"


class _GatedAssessor:
    """The rubric and pairwise assessor the search calls; every call goes through the gate."""

    def __init__(self, gate: ModelCallGate, port: RubricAssessorPort) -> None:
        self._gate = gate
        self._port = port

    @property
    def assessor(self) -> EvalRevisionRef:
        return self._port.assessor

    def assess(self, rubric: Rubric, submission: BlindedSubmission) -> RubricScores | None:
        return self._gate.call(
            self._port, ConsumptionKind.ASSESSMENT_CALL, lambda: self._port.assess(rubric, submission)
        )


class _GatedComparator(_GatedAssessor):
    """A pairwise assessor behind the gate; its reported usage is recorded here, once."""

    def __init__(self, gate: ModelCallGate, port: PairwiseAssessorPort) -> None:
        super().__init__(gate, port)
        self._judge = port

    def assess_pair(self, rubric: Rubric, first: BlindedSubmission, second: BlindedSubmission) -> PairwiseAnswer | None:
        def dispatch() -> PairwiseAnswer | None:
            return self._judge.assess_pair(rubric, first, second)

        if is_model_backed(self._judge):
            answer = self._gate.call(self._judge, ConsumptionKind.ASSESSMENT_CALL, dispatch)
        else:
            answer = dispatch()
            if answer is not None and answer.usage is not None:
                self._gate.unreserved(answer.usage, ConsumptionKind.ASSESSMENT_CALL)
        return None if answer is None else answer.model_copy(update={"usage": None})


def record_drained_calls(
    component: object,
    *,
    record: Callable[..., object] | None,
    scope: AdasExperimentScope,
    call_id: str,
    kind: ConsumptionKind,
    unrecordable: Callable[[float], None],
) -> str | None:
    """Record the calls a component reports after making them; returns a failure type.

    A component that makes model calls reports them through ``drain_model_usages`` and their
    measured duration through ``drain_model_wall_seconds``. A component that does not report
    the duration is recorded with an unknown wall time (``None``, never zero); one that does not
    report usages makes no accounted call. ``record`` None charges the tokens to ``unrecordable``.
    """
    if not isinstance(component, ModelUsageDrain):
        return None
    try:
        usages: tuple[ModelUsage, ...] = tuple(component.drain_model_usages())
        wall_seconds = measured_call_seconds(component)
        if not usages:
            return None
        if record is None:
            unrecordable(sum(item.tokens for item in usages))
            return None
        record(scope, call_id, kind, usages, wall_seconds=wall_seconds)
    except Exception as exc:
        _LOGGER.warning("ADAS model call accounting failed: %s", type(exc).__name__)
        return type(exc).__name__
    return None
