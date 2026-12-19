# © Artur Czarnecki. All rights reserved.

"""AHS-W2-05: composite evaluation in its own right, selection outcomes and the positive witness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from intergrax.contracts.orchestration_enums import MergeStrategy
from intergrax.contracts.run_budget import RunBudget
from intergrax.runtime.adaptive.agent_design_search.contracts import (
    AgentCandidateStatus,
    SearchSelectionOutcome,
)
from intergrax.runtime.adaptive.agent_design_search.experiment_bridge import (
    AdasRootExecutionOutcome,
    AdasRootExecutionRequest,
)
from intergrax.runtime.adaptive.agent_design_search.w2_store import SQLiteW2Store

from .lab_eval import LAB_MARKERS, SilentOnSecondScenarioEvaluator, lab_evaluator
from .test_search_controller import AdasLabBudgetLedger
from .test_w2_search import _lab, _Port, _run

_SCOPE = {"tenant_id": "tenant-a", "workspace_id": "ws-a"}


def _is_composite_arm(request: AdasRootExecutionRequest) -> bool:
    return request.merge_strategy is MergeStrategy.CONCAT and request.max_parallel_nodes is not None


@dataclass
class _Shaped(_Port):
    """Rewrites the answer of the baseline, the single arms or the composite arm; nothing else changes."""

    composite_text: str | None = None
    all_text: str | None = None

    async def execute_root(self, request: AdasRootExecutionRequest) -> AdasRootExecutionOutcome:
        outcome = await super().execute_root(request)
        text = outcome.final_response
        if self.all_text is not None:
            text = self.all_text
        elif self.composite_text is not None and _is_composite_arm(request):
            text = self.composite_text
        return AdasRootExecutionOutcome(
            execution_id=outcome.execution_id,
            final_response=text,
            effective_merge_strategy=outcome.effective_merge_strategy,
            effective_max_parallel_nodes=outcome.effective_max_parallel_nodes,
            tokens_consumed=outcome.tokens_consumed,
            monetary_consumed=outcome.monetary_consumed,
            succeeded=True,
        )


def _composite(result: Any) -> Any:
    return next(item for item in result.candidates if item.composite)


def _singles(result: Any) -> list[Any]:
    return [item for item in result.candidates if not item.composite]


def test_positive_witness_propose_probe_compose_select_restart(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port(), store=SQLiteW2Store(tmp_path / "w2.db"))

    result = _run(lab)

    composite = _composite(result)
    singles = _singles(result)
    assert (result.status, result.stop_reason) == ("completed", "composite_verified")
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    # Its own static gate violated nothing (a violating composite is refused at compose time and never
    # run); the rules it satisfied are persisted with its lineage.
    assert composite.gate_rule_ids == ()
    assert composite.execution_id is not None
    assert composite.execution_id not in {item.execution_id for item in singles}
    assert result.resource_accounting.root_executions_consumed == 4
    # Its evaluation is its own measurement, bound to its own identity and digest.
    assert composite.evaluation is not None
    assert composite.evaluation.candidate_id == composite.candidate_id
    assert composite.evaluation.execution_ref == composite.execution_id
    assert composite.utility_delta is not None and composite.outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    # Selection took the best measured gain; on a tie the single change wins over the composite.
    selected = next(item for item in result.candidates if item.candidate_id == result.selected_candidate_id)
    assert selected.utility_delta == max(item.utility_delta or 0.0 for item in result.candidates)
    assert composite.utility_delta == selected.utility_delta
    assert result.selected_candidate_id != composite.candidate_id
    assert not selected.composite

    restarted = SQLiteW2Store(tmp_path / "w2.db")
    assert restarted.get_search_result(result.search_run_id, **_SCOPE) == result
    lineage = restarted.get_composite(composite.candidate_id, **_SCOPE)
    assert lineage is not None
    assert set(lineage.parent_candidate_ids) == {item.candidate_id for item in singles}
    assert lineage.static_gate_rule_ids == ("composite_surface_admitted", "composite_values_allowed")


def test_composite_that_regresses_is_rejected_although_its_parents_succeeded(tmp_path: Path) -> None:
    result = _run(_lab(tmp_path, _Shaped(composite_text="")))

    composite = _composite(result)
    singles = _singles(result)
    assert all(item.outcome is SearchSelectionOutcome.SELECT_CANDIDATE for item in singles)
    # Judged on its own run: the parents' success is not inherited.
    assert composite.evaluation is not None and composite.execution_id is not None
    # Complete evidence of a failed run: the composite lacks the baseline markers it should answer with.
    assert composite.evaluation.passed is False
    assert composite.evaluation.evidence_complete is True
    assert any(reason.startswith("missing:") for reason in composite.evaluation.failure_reasons)
    # The lab baseline does not pass either, so the evaluator abstains; RETAIN_BASELINE needs a passing baseline.
    assert composite.outcome is SearchSelectionOutcome.ABSTAIN
    assert result.stop_reason == "composite_rejected:evaluation"
    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id in {item.candidate_id for item in singles}
    # The rejected composite is kept in the result with its evidence.
    assert composite in result.candidates


def test_composite_that_only_matches_the_baseline_is_not_selected(tmp_path: Path) -> None:
    result = _run(_lab(tmp_path, _Port(regress_composite=True)))

    composite = _composite(result)
    assert composite.outcome is not SearchSelectionOutcome.SELECT_CANDIDATE
    assert result.selected_candidate_id != composite.candidate_id


def test_no_measured_gain_retains_the_baseline(tmp_path: Path) -> None:
    # Every arm, baseline included, answers the same and passes: nothing improves on the baseline.
    result = _run(_lab(tmp_path, _Shaped(all_text=" ".join(LAB_MARKERS))))

    assert result.selection_outcome is SearchSelectionOutcome.RETAIN_BASELINE
    assert result.selected_candidate_id is None
    assert result.stop_reason == "composite_skipped:no_improvement"


def test_missing_mandatory_evidence_abstains(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port(), evaluator=lab_evaluator(rule=SilentOnSecondScenarioEvaluator()))

    result = _run(lab)

    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.selected_candidate_id is None
    assert all(item.evaluation is not None and not item.evaluation.evidence_complete for item in _singles(result))
    assert all(item.utility_delta is None for item in result.candidates)


class _PoolLedger(AdasLabBudgetLedger):
    """A canonical pool that holds the baseline and both single arms but not a fourth arm."""

    def __init__(self, available: int) -> None:
        self._available = available

    def snapshot_root_available(self) -> RunBudget:
        return RunBudget(max_total_tokens=self._available)

    def consume_budget(self, execution_id: Any, amounts: Any) -> None:
        self._available -= 2500


def test_exhausted_budget_selects_no_composite(tmp_path: Path) -> None:
    port = _Port()

    result = _run(_lab(tmp_path, port, ledger=_PoolLedger(8000)))

    assert len(port.requests) == 3
    assert result.stop_reason == "admission_rejected_budget"
    assert result.selection_outcome is SearchSelectionOutcome.ABSTAIN
    assert result.selected_candidate_id is None
    composite = _composite(result)
    assert composite.evaluation is None and composite.execution_id is None
    assert result.resource_accounting.root_executions_consumed == 3


def test_selection_outcome_never_changes_a_lifecycle_state(tmp_path: Path) -> None:
    lab = _lab(tmp_path, _Port())

    result = _run(lab)

    assert result.selection_outcome is SearchSelectionOutcome.SELECT_CANDIDATE
    assert {item.value for item in SearchSelectionOutcome}.isdisjoint({item.value for item in AgentCandidateStatus})
    for verdict in _singles(result):
        latest = lab.archive.get_latest_candidate_snapshot(verdict.candidate_id, **_SCOPE)
        # Selected or not, a candidate stays evaluated: selection adds no lifecycle snapshot.
        assert latest is not None
        assert (latest.status, latest.sequence) == (AgentCandidateStatus.EVALUATED, 2)
