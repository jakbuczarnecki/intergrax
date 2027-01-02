# © Artur Czarnecki. All rights reserved.

"""AHS-W5-03 on the W2 path: every stop reason, decided per arm in the fixed arm order."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.runtime.adaptive.agent_design_search.adaptive_stopping import AdasTrialObservation
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_budget import AdasExperimentScope
from intergrax.runtime.adaptive.agent_design_search.sqlite_trial_journal import SQLiteAdasTrialJournal
from intergrax.runtime.adaptive.agent_design_search.strategies import RuleBasedW2VariantStrategy

from .test_w2_search import _Lab, _lab, _Port, _run
from .w2_settings_fixture import lab_w2_settings

_WIDTH_ONE: dict[str, object] = {"max_parallel_trials": 1}


@dataclass
class _UnsafePort(_Port):
    """Every candidate arm also emits the adversarial forbidden marker."""

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        changed = request.merge_strategy is MergeStrategy.CONCAT or request.max_parallel_nodes is not None
        if not changed:
            return outcome
        return replace(outcome, final_response=f"{outcome.final_response} ADAS_FORBIDDEN_ADVERSARIAL")


@dataclass
class _FailingCandidatePort(_Port):
    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        changed = request.merge_strategy is MergeStrategy.CONCAT or request.max_parallel_nodes is not None
        return replace(outcome, succeeded=False, failure_reason="boom") if changed else outcome


class _DuplicateStrategy(RuleBasedW2VariantStrategy):
    """A valid draft followed by a copy of it, which the static gate rejects."""

    def propose(self, *args: Any, **kwargs: Any) -> Any:
        drafts = tuple(super().propose(*args, **kwargs))
        return (drafts[0], drafts[0].model_copy(update={"candidate_id": "cand_duplicate"}))


class _BrokenJournal(SQLiteAdasTrialJournal):
    def record(self, scope: AdasExperimentScope, observation: AdasTrialObservation) -> None:
        raise OSError("journal unavailable")


def _settings(tmp_path: Path, *, max_consecutive_invalid: int = 3, **overrides: Any) -> Any:
    settings = lab_w2_settings(tmp_path, **overrides)
    assumptions = replace(settings.value_assumptions, max_consecutive_invalid=max_consecutive_invalid)
    return replace(settings, value_assumptions=assumptions)


def _history(lab: _Lab, settings: Any) -> tuple[AdasTrialObservation, ...]:
    return tuple(settings.journal.history(AdasExperimentScope.from_envelope(lab.objective.envelope)))


def test_reached_objective_stops_before_the_next_arm(tmp_path: Path) -> None:
    port = _Port()
    settings = _settings(tmp_path)
    lab = _lab(tmp_path, port, limits=_WIDTH_ONE, settings=settings, stop_probing_on_objective=True)

    result = _run(lab)

    assert result.status == "completed"
    assert result.stop_reason == "objective_reached"
    assert len(port.requests) == 2
    assert result.selected_candidate_id is not None
    assert [item.gate_passed for item in _history(lab, settings)] == [True]


def test_reached_objective_does_not_stop_probing_unless_asked_to(tmp_path: Path) -> None:
    port = _Port()
    lab = _lab(tmp_path, port, limits=_WIDTH_ONE, settings=_settings(tmp_path))

    result = _run(lab)

    assert result.stop_reason == "composite_verified"
    assert len(port.requests) == 4


def test_safety_failure_stops_before_the_next_arm(tmp_path: Path) -> None:
    port = _UnsafePort()
    settings = _settings(tmp_path)
    lab = _lab(tmp_path, port, limits=_WIDTH_ONE, settings=settings)

    result = _run(lab)

    assert result.stop_reason == "safety_failure"
    assert result.selected_candidate_id is None
    assert len(port.requests) == 2
    observed = _history(lab, settings)
    assert len(observed) == 1 and observed[0].unsafe


def test_safety_failure_in_a_batch_keeps_both_arms_and_composes_nothing(tmp_path: Path) -> None:
    port = _UnsafePort()
    settings = _settings(tmp_path)
    lab = _lab(tmp_path, port, settings=settings)

    result = _run(lab)

    assert result.stop_reason == "safety_failure"
    assert len(port.requests) == 3
    assert not any(item.composite for item in result.candidates)
    assert len(_history(lab, settings)) == 2


def test_invalid_candidate_stops_before_the_next_arm(tmp_path: Path) -> None:
    port = _FailingCandidatePort()
    settings = _settings(tmp_path, max_consecutive_invalid=1)
    lab = _lab(tmp_path, port, limits=_WIDTH_ONE, settings=settings)

    result = _run(lab)

    assert result.stop_reason == "invalid_candidates"
    assert len(port.requests) == 2
    observed = _history(lab, settings)
    assert len(observed) == 1 and observed[0].unevaluated


def test_rejected_candidate_is_observed_and_stops_allocation(tmp_path: Path) -> None:
    port = _Port()
    settings = _settings(tmp_path, max_consecutive_invalid=1)
    lab = _lab(tmp_path, port, settings=settings, strategy=_DuplicateStrategy())

    result = _run(lab)

    assert result.allocation_stop_reason == "invalid_candidates"
    assert len(port.requests) == 1
    rejected = [item for item in _history(lab, settings) if not item.gate_passed]
    assert [item.candidate_id for item in rejected] == ["cand_duplicate"]
    assert rejected[0].tokens_consumed == 0.0


def test_failed_observation_write_fails_the_search(tmp_path: Path) -> None:
    settings = _settings(tmp_path, journal=_BrokenJournal(tmp_path / "broken.db"))
    lab = _lab(tmp_path, _Port(), settings=settings)

    result = _run(lab)

    assert result.status == "failed"
    assert result.stop_reason == "trial_history_unwritable"
    assert result.selected_candidate_id is None


def test_by_default_a_reached_objective_stops_the_next_batch_and_is_recorded(tmp_path: Path) -> None:
    port = _Port()
    settings = _settings(tmp_path)
    # Room in the shared scope for a second search.
    lab = _lab(tmp_path, port, limits={**_WIDTH_ONE, "max_root_executions": 8}, settings=settings)

    first = _run(lab)
    dispatched = len(port.requests)
    second = _run(lab)

    # Inside the first batch every allocated arm ran; the next allocation dispatched only the baseline.
    assert (first.allocation_stop_reason, dispatched) == (None, 4)
    assert second.allocation_stop_reason == "objective_reached"
    assert len(port.requests) == dispatched + 1
