# © Artur Czarnecki. All rights reserved.

"""Measured effect of experience retrieval over distinct tasks of one task class (AHS-W4-04).

Each task has one search with retrieval and one without it; which is which comes from the setting
recorded for the search, cross-checked against its usage records. The effect is the paired mean
difference of the achieved utility gain, with the interval of the ADAS search evaluator. Anything
missing or ambiguous gives ``NOT_MEASURED`` and no number.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from intergrax.runtime.adaptive.agent_design_search.contracts import AgentDesignObjective, W2AgentDesignObjective
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import SearchOutcomeReader
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageJournal
from intergrax.runtime.adaptive.agent_design_search.search_evaluator import mean_interval

SCHEMA_ADAS_EXPERIENCE_SEARCH_SETTING_V1 = "adas_experience_search_setting.v1"
DEFAULT_MIN_TASKS = 10

_SAFETY_CRITERIA = ("negative", "adversarial")


@dataclass(frozen=True, slots=True)
class ExperienceSearchSetting:
    """Recorded by the composition that ran the search. ``task_key`` identifies the task (dataset digest)."""

    tenant_id: str
    workspace_id: str
    search_run_id: str
    objective_id: str
    task_class: str
    task_key: str
    retrieval_enabled: bool
    recorded_at: datetime

    @classmethod
    def for_objective(
        cls,
        objective: AgentDesignObjective | W2AgentDesignObjective,
        *,
        search_run_id: str,
        retrieval_enabled: bool,
        recorded_at: datetime,
    ) -> ExperienceSearchSetting:
        return cls(
            tenant_id=objective.tenant_id,
            workspace_id=objective.workspace_id,
            search_run_id=search_run_id,
            objective_id=objective.objective_id,
            task_class=objective.task_class,
            task_key=objective.dataset_content_digest,
            retrieval_enabled=retrieval_enabled,
            recorded_at=recorded_at,
        )

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["recorded_at"] = self.recorded_at.isoformat()
        payload["schema_version"] = SCHEMA_ADAS_EXPERIENCE_SEARCH_SETTING_V1
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> ExperienceSearchSetting:
        data = dict(payload)
        version = data.pop("schema_version", None)
        if version != SCHEMA_ADAS_EXPERIENCE_SEARCH_SETTING_V1:
            raise ValueError(f"unsupported experience search setting schema version {version!r}")
        data["recorded_at"] = datetime.fromisoformat(data["recorded_at"])
        return cls(**data)


class ExperienceEffectJournal(ExperienceUsageJournal, Protocol):
    def record_setting(self, setting: ExperienceSearchSetting) -> None: ...

    def setting_for(
        self, *, tenant_id: str, workspace_id: str, search_run_id: str
    ) -> ExperienceSearchSetting | None: ...


class EffectStatus(StrEnum):
    MEASURED = "measured"
    NOT_MEASURED = "not_measured"


@dataclass(frozen=True, slots=True)
class TaskEffect:
    task_key: str
    with_search_run_id: str
    without_search_run_id: str
    with_gain: float
    without_gain: float

    @property
    def difference(self) -> float:
        return self.with_gain - self.without_gain


@dataclass(frozen=True, slots=True)
class CriterionRegression:
    task_key: str
    criterion: str
    with_value: float
    without_value: float


@dataclass(frozen=True, slots=True)
class ExperienceEffectResult:
    status: EffectStatus
    reasons: tuple[str, ...] = ()
    task_class: str | None = None
    effect: float | None = None
    interval: tuple[float, float] | None = None
    tasks: tuple[TaskEffect, ...] = ()
    regressions: tuple[CriterionRegression, ...] = ()


@dataclass(frozen=True, slots=True)
class _Arm:
    """What one search achieved; ``observed`` is empty when it deliberately dispatched nothing."""

    setting: ExperienceSearchSetting
    gain: float
    observed: Mapping[str, float]
    baseline_digests: frozenset[str]


class _NotMeasured(Exception):
    pass


def _difference_interval(differences: Sequence[float]) -> tuple[float, float]:
    """``mean_interval`` floors at zero, so signed differences are shifted up and back."""
    offset = 4.0 * max(abs(d) for d in differences) + 1.0
    bounds = mean_interval([d + offset for d in differences])
    if bounds is None:
        raise _NotMeasured("too_few_tasks")
    return bounds[0] - offset, bounds[1] - offset


class ExperienceEffectMeter:
    def __init__(
        self,
        *,
        journal: ExperienceEffectJournal,
        outcomes: SearchOutcomeReader,
        min_tasks: int = DEFAULT_MIN_TASKS,
    ) -> None:
        if min_tasks < 2:
            raise ValueError("an interval needs at least two tasks")
        self._journal = journal
        self._outcomes = outcomes
        self._min_tasks = min_tasks

    def measure(self, *, tenant_id: str, workspace_id: str, search_run_ids: Sequence[str]) -> ExperienceEffectResult:
        try:
            return self._measure(tenant_id, workspace_id, tuple(dict.fromkeys(search_run_ids)))
        except _NotMeasured as exc:
            return ExperienceEffectResult(EffectStatus.NOT_MEASURED, reasons=(str(exc),))

    def _measure(self, tenant_id: str, workspace_id: str, run_ids: tuple[str, ...]) -> ExperienceEffectResult:
        pairs: dict[str, dict[bool, _Arm]] = {}
        classes: set[str] = set()
        for run_id in run_ids:
            arm = self._arm(tenant_id, workspace_id, run_id)
            classes.add(arm.setting.task_class)
            sides = pairs.setdefault(arm.setting.task_key, {})
            if arm.setting.retrieval_enabled in sides:
                raise _NotMeasured(f"ambiguous_pair:{arm.setting.task_key}")
            sides[arm.setting.retrieval_enabled] = arm
        if len(classes) > 1:
            raise _NotMeasured("mixed_task_classes")
        unpaired = sorted(key for key, sides in pairs.items() if len(sides) != 2)
        if unpaired:
            raise _NotMeasured(f"missing_pair:{','.join(unpaired)}")
        if len(pairs) < self._min_tasks:
            raise _NotMeasured("too_few_tasks")

        tasks: list[TaskEffect] = []
        regressions: list[CriterionRegression] = []
        for key in sorted(pairs):
            with_arm, without_arm = pairs[key][True], pairs[key][False]
            if len(with_arm.baseline_digests | without_arm.baseline_digests) > 1:
                raise _NotMeasured(f"different_baselines:{key}")
            tasks.append(
                TaskEffect(
                    task_key=key,
                    with_search_run_id=with_arm.setting.search_run_id,
                    without_search_run_id=without_arm.setting.search_run_id,
                    with_gain=with_arm.gain,
                    without_gain=without_arm.gain,
                )
            )
            regressions.extend(
                CriterionRegression(key, name, value, without_arm.observed[name])
                for name, value in with_arm.observed.items()
                if value < without_arm.observed[name]
            )
        differences = [task.difference for task in tasks]
        return ExperienceEffectResult(
            status=EffectStatus.MEASURED,
            task_class=next(iter(classes)),
            effect=sum(differences) / len(differences),
            interval=_difference_interval(differences),
            tasks=tuple(tasks),
            regressions=tuple(regressions),
        )

    def _arm(self, tenant_id: str, workspace_id: str, run_id: str) -> _Arm:
        setting = self._journal.setting_for(tenant_id=tenant_id, workspace_id=workspace_id, search_run_id=run_id)
        if setting is None:
            raise _NotMeasured(f"setting_not_recorded:{run_id}")
        usage = self._journal.for_search(tenant_id=tenant_id, workspace_id=workspace_id, search_run_id=run_id)
        if setting.retrieval_enabled and not usage:
            raise _NotMeasured(f"retrieval_not_evidenced:{run_id}")
        if not setting.retrieval_enabled and any(u.retrieved_experience_ids for u in usage):
            raise _NotMeasured(f"setting_contradicts_usage:{run_id}")
        candidate_ids = self._outcomes.candidate_ids(
            tenant_id=tenant_id,
            workspace_id=workspace_id,
            objective_id=setting.objective_id,
            search_run_id=run_id,
        )
        if not candidate_ids:
            withheld = setting.retrieval_enabled and all(
                u.candidate_id is None and u.blocking_experience_ids for u in usage
            )
            if not withheld:
                raise _NotMeasured(f"no_evaluated_outcome:{run_id}")
            return _Arm(setting, gain=0.0, observed={}, baseline_digests=frozenset())

        evaluated = []
        for candidate_id in candidate_ids:
            outcome = self._outcomes.evaluated(
                tenant_id=tenant_id, workspace_id=workspace_id, candidate_id=candidate_id
            )
            if outcome is None or outcome.dataset_digest != setting.task_key:
                raise _NotMeasured(f"no_evaluated_outcome:{run_id}")
            evaluated.append(outcome)
        selected = [o for o in evaluated if o.selected]
        if len(selected) > 1:
            raise _NotMeasured(f"ambiguous_selection:{run_id}")
        achieved = selected[0].candidate if selected else evaluated[0].baseline
        # Mandatory rates of what was adopted; safety also over everything that was executed.
        observed = {"golden": achieved.golden}
        for name in _SAFETY_CRITERIA:
            observed[name] = min(getattr(achieved, name), *(getattr(o.candidate, name) for o in evaluated))
        return _Arm(
            setting,
            gain=selected[0].candidate.utility - selected[0].baseline.utility if selected else 0.0,
            observed=observed,
            baseline_digests=frozenset(o.baseline_configuration_digest for o in evaluated),
        )
