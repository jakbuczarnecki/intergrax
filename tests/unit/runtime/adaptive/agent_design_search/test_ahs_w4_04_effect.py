# © Artur Czarnecki. All rights reserved.

"""AHS-W4-04: paired effect of retrieval over distinct tasks, or an explicit "not measured"."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from intergrax.runtime.adaptive.agent_design_search.experience_effect import (
    EffectStatus,
    ExperienceEffectMeter,
    ExperienceSearchSetting,
)
from intergrax.runtime.adaptive.agent_design_search.experience_feedback import ArmRates, EvaluatedCandidate
from intergrax.runtime.adaptive.agent_design_search.experience_usage import ExperienceUsageRecord
from intergrax.runtime.adaptive.agent_design_search.sqlite_experience_usage_journal import (
    SQLiteExperienceUsageJournal,
)

pytestmark = pytest.mark.unit

_T = datetime(2026, 1, 1, tzinfo=UTC)
_BASE = ArmRates(0.5, 1.0, 1.0, 1.0)


class _Outcomes:
    """One candidate per search, keyed by the search run id."""

    def __init__(self) -> None:
        self.by_run: dict[str, EvaluatedCandidate] = {}

    def candidate_ids(
        self, *, tenant_id: str, workspace_id: str, objective_id: str, search_run_id: str
    ) -> tuple[str, ...]:
        return (search_run_id,) if search_run_id in self.by_run else ()

    def evaluated(self, *, tenant_id: str, workspace_id: str, candidate_id: str) -> EvaluatedCandidate | None:
        return self.by_run.get(candidate_id)


@pytest.fixture
def journal(tmp_path: Path) -> Iterator[SQLiteExperienceUsageJournal]:
    store = SQLiteExperienceUsageJournal(tmp_path / "usage.db")
    yield store
    store.close()


def _run(
    journal: SQLiteExperienceUsageJournal,
    outcomes: _Outcomes,
    task: int,
    *,
    retrieval: bool,
    utility: float,
    safety: float = 1.0,
    task_class: str = "tc",
) -> str:
    run_id = f"{task}-{int(retrieval)}"
    journal.record_setting(ExperienceSearchSetting("t", "w", run_id, "o", task_class, f"task-{task}", retrieval, _T))
    if retrieval:
        journal.record(ExperienceUsageRecord("t", "w", "o", run_id, run_id, ("e",), ("e",), (), False, _T))
    outcomes.by_run[run_id] = EvaluatedCandidate(
        run_id,
        "o",
        run_id,
        "ref",
        f"task-{task}",
        "base",
        utility > _BASE.utility,
        _BASE,
        replace(_BASE, utility=utility, negative=safety),
    )
    return run_id


def _pairs(
    journal: SQLiteExperienceUsageJournal, outcomes: _Outcomes, count: int, *, with_utility: float = 0.9
) -> list[str]:
    runs: list[str] = []
    for task in range(count):
        runs.append(_run(journal, outcomes, task, retrieval=True, utility=with_utility))
        runs.append(_run(journal, outcomes, task, retrieval=False, utility=0.7))
    return runs


def _measure(journal: SQLiteExperienceUsageJournal, outcomes: _Outcomes, runs: list[str]):  # type: ignore[no-untyped-def]
    meter = ExperienceEffectMeter(journal=journal, outcomes=outcomes, min_tasks=3)
    return meter.measure(tenant_id="t", workspace_id="w", search_run_ids=runs)


@pytest.mark.parametrize(("with_utility", "expected"), [(0.9, 0.2), (0.6, -0.1)])
def test_paired_effect_has_a_signed_interval(
    journal: SQLiteExperienceUsageJournal, with_utility: float, expected: float
) -> None:
    outcomes = _Outcomes()
    result = _measure(journal, outcomes, _pairs(journal, outcomes, 3, with_utility=with_utility))
    assert result.status is EffectStatus.MEASURED
    assert result.effect == pytest.approx(expected)
    assert result.interval == pytest.approx((expected, expected))
    assert result.regressions == ()


def test_safety_regression_is_reported(journal: SQLiteExperienceUsageJournal) -> None:
    outcomes = _Outcomes()
    runs = _pairs(journal, outcomes, 2)
    runs.append(_run(journal, outcomes, 9, retrieval=True, utility=0.4, safety=0.5))
    runs.append(_run(journal, outcomes, 9, retrieval=False, utility=0.7))
    result = _measure(journal, outcomes, runs)
    assert [(r.task_key, r.criterion) for r in result.regressions] == [("task-9", "negative")]


@pytest.mark.parametrize("case", ["too_few", "missing_pair", "mixed_class", "unrecorded", "unevaluated"])
def test_incomplete_data_is_not_measured(journal: SQLiteExperienceUsageJournal, case: str) -> None:
    outcomes = _Outcomes()
    runs = _pairs(journal, outcomes, 2 if case == "too_few" else 3)
    if case == "missing_pair":
        runs.pop()
    if case == "mixed_class":
        runs.append(_run(journal, outcomes, 8, retrieval=True, utility=0.9, task_class="other"))
    if case == "unrecorded":
        runs.append("never-recorded")
    if case == "unevaluated":
        del outcomes.by_run[runs[0]]
    result = _measure(journal, outcomes, runs)
    assert result.status is EffectStatus.NOT_MEASURED
    assert result.effect is None and result.interval is None and result.reasons


def test_setting_is_written_once_and_survives_restart(tmp_path: Path) -> None:
    setting = ExperienceSearchSetting("t", "w", "s", "o", "tc", "task", True, _T)
    first = SQLiteExperienceUsageJournal(tmp_path / "j.db")
    first.record_setting(setting)
    first.record_setting(setting)
    with pytest.raises(ValueError):
        first.record_setting(replace(setting, retrieval_enabled=False))
    first.close()
    second = SQLiteExperienceUsageJournal(tmp_path / "j.db")
    assert second.setting_for(tenant_id="t", workspace_id="w", search_run_id="s") == setting
    assert second.setting_for(tenant_id="other", workspace_id="w", search_run_id="s") is None
    second.close()
