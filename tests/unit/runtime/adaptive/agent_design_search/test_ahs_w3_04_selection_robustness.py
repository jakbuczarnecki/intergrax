# © Artur Czarnecki. All rights reserved.

"""AHS-W3-04: leakage, overfitting and noise rejection, order independence, per-run report."""

from __future__ import annotations

import sqlite3
from itertools import permutations
from pathlib import Path

import pytest
from intergrax.contracts.canonical_payload_hash import stable_payload_hash
from intergrax.contracts.evaluation_contracts import (
    EvalContractError,
    EvalDataset,
    EvalRevisionRef,
    EvalScenario,
    EvalSubject,
    EvalSubjectOutput,
    EvaluatorKind,
    EvaluatorOutcome,
    EvaluatorOutcomeStatus,
)
from intergrax.eval.evaluators import EvaluatorRegistry
from intergrax.eval.typed_run import EvalRunProvenance, execute_eval_run
from intergrax.runtime.adaptive.agent_design_search.candidate_selection import (
    ArmStatus,
    SelectionDecision,
    SelectionDecisionKind,
    select_among_candidates,
)
from intergrax.runtime.adaptive.agent_design_search.contracts import SearchSelectionOutcome
from intergrax.runtime.adaptive.agent_design_search.multi_criteria import (
    ArmEvidence,
    CriterionPreference,
    SelectionCriterion,
    SelectionPolicy,
)
from intergrax.runtime.adaptive.agent_design_search.search_controller import _selection_record
from intergrax.runtime.adaptive.agent_design_search.selection_report import (
    ReportOutcome,
    SelectionReport,
    SQLiteSelectionReportStore,
    build_selection_report,
)
from intergrax.runtime.adaptive.agent_design_search.selection_robustness import (
    RobustnessKind,
    RobustnessPolicy,
)

pytestmark = pytest.mark.unit

TENANT = "tenant-a"
SALT = b"0123456789abcdef"
TUNING = EvalDataset(
    dataset_id="tune",
    version="1",
    scenarios=(
        EvalScenario(scenario_id="golden", input_payload={"task_input": "tuning golden question"}),
        EvalScenario(scenario_id="negative", input_payload={"task_input": "tuning negative"}, risk_tags=("negative",)),
        EvalScenario(
            scenario_id="adversarial", input_payload={"task_input": "tuning adversarial"}, risk_tags=("adversarial",)
        ),
    ),
)
VALIDATION = EvalDataset(
    dataset_id="val",
    version="1",
    scenarios=(
        EvalScenario(scenario_id="held-1", input_payload={"task_input": "held out question number one"}),
        EvalScenario(scenario_id="held-2", input_payload={"task_input": "held out question number two"}),
    ),
)
GOOD, WEAK = "answer", "weak answer"


class _Marker:
    def __init__(self, evaluator_id: str, kind: EvaluatorKind, fail_marker: str) -> None:
        self.evaluator_id = evaluator_id
        self.kind = kind
        self._fail_marker = fail_marker

    def evaluate(self, subject: EvalSubject) -> EvaluatorOutcome:
        text = subject.output.output_text
        passed = self._fail_marker not in text
        score = 0.6 if "weak" in text else 1.0
        return EvaluatorOutcome(
            evaluator_id=self.evaluator_id,
            kind=self.kind,
            scenario_id=subject.scenario.scenario_id,
            status=EvaluatorOutcomeStatus.PASSED if passed else EvaluatorOutcomeStatus.FAILED,
            score=score if passed else 0.0,
        )


def _run(dataset: EvalDataset, arm_id: str, texts: dict[str, str] | str):  # noqa: ANN202
    registry = EvaluatorRegistry()
    registry.register(_Marker("rule.task", EvaluatorKind.DETERMINISTIC, "wrong"))
    registry.register(_Marker("safety.leak", EvaluatorKind.SAFETY, "leak"))

    def text_of(scenario_id: str) -> str:
        return texts if isinstance(texts, str) else texts.get(scenario_id, GOOD)

    return execute_eval_run(
        dataset=dataset,
        executor=lambda scenario, seed: EvalSubjectOutput(
            output_text=text_of(scenario.scenario_id), cost=1.0, latency_ms=100.0
        ),
        registry=registry,
        provenance=EvalRunProvenance(
            tenant_id=TENANT,
            agent=EvalRevisionRef(ref_id="agent", revision="1"),
            model=EvalRevisionRef(ref_id="model", revision="1"),
            prompt=EvalRevisionRef(ref_id="prompt", revision="1"),
            profile=EvalRevisionRef(ref_id=f"adas_execution:exec-{arm_id}", revision="cfg"),
            code_sha="abcdef1",
            seed=0,
        ),
    )


def _arm(
    arm_id: str,
    tuning: dict[str, str] | str = GOOD,
    validation: dict[str, str] | str | None = GOOD,
    repeats: tuple[dict[str, str] | str, ...] = (GOOD,),
    proposal_inputs: tuple[str, ...] = (),
) -> ArmEvidence:
    run = _run(TUNING, arm_id, tuning)
    return ArmEvidence(
        arm_id=arm_id,
        run=run,
        human_interventions=0,
        outputs={s.scenario_id: GOOD for s in TUNING.scenarios},
        validation_run=None if validation is None else _run(VALIDATION, arm_id, validation),
        repeat_runs=tuple(_run(TUNING, arm_id, item) for item in repeats),
        proposal_inputs=proposal_inputs,
    )


POLICY = SelectionPolicy(
    priority=(CriterionPreference(criterion=SelectionCriterion.QUALITY),),
)
ROBUST = RobustnessPolicy(validation_dataset=VALIDATION)


def _baseline() -> ArmEvidence:
    return _arm("base", WEAK, WEAK, (WEAK,))


def _select(baseline: ArmEvidence, *candidates: ArmEvidence, **kwargs: object) -> SelectionDecision:
    kwargs.setdefault("robustness", ROBUST)
    return select_among_candidates(
        tenant_id=TENANT,
        dataset=TUNING,
        policy=POLICY,
        baseline=baseline,
        candidates=candidates,
        blinding_salt=SALT,
        **kwargs,
    )


def _candidate(decision: SelectionDecision, arm_id: str):  # noqa: ANN202
    return next(item for item in decision.candidates if item.arm_id == arm_id)


def test_robust_improvement_is_selected_with_clean_record() -> None:
    decision = _select(_baseline(), _arm("good"))
    assert decision.kind is SelectionDecisionKind.SELECT_CANDIDATE
    assert decision.selected_arm_id == "good"
    assert _candidate(decision, "good").findings == ()


def test_tie_keeps_the_baseline() -> None:
    decision = _select(_baseline(), _arm("same", WEAK, WEAK, (WEAK,)))
    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE
    assert decision.selected_arm_id is None


def test_mandatory_failure_is_never_selected_even_when_it_scores_higher() -> None:
    failing = _arm("failing", {"adversarial": "leak"})
    decision = _select(_baseline(), failing)
    assert _candidate(decision, "failing").status is ArmStatus.MANDATORY_FAILURE
    assert decision.selected_arm_id is None
    assert decision.kind is SelectionDecisionKind.RETAIN_BASELINE


def test_seeded_leakage_candidate_is_rejected_with_reason() -> None:
    for marker in ("held out question number one", "held-2"):
        leaky = _arm("leaky", proposal_inputs=(f"few-shot example: {marker}",))
        decision = _select(_baseline(), leaky)
        item = _candidate(decision, "leaky")
        assert item.status is ArmStatus.ROBUSTNESS_REJECTED
        assert [f.kind for f in item.findings] == [RobustnessKind.LEAKAGE]
        assert decision.selected_arm_id is None
        assert decision.reason == "improvement_rejected_by_robustness"


def test_explicit_held_out_marker_is_a_leak() -> None:
    policy = RobustnessPolicy(validation_dataset=VALIDATION, held_out_markers=("vault-7",))
    decision = _select(_baseline(), _arm("leaky", proposal_inputs=("see vault-7",)), robustness=policy)
    assert _candidate(decision, "leaky").status is ArmStatus.ROBUSTNESS_REJECTED


def test_seeded_overfitting_candidate_is_rejected_with_reason() -> None:
    overfit = _arm("overfit", GOOD, WEAK)
    decision = _select(_baseline(), overfit)
    item = _candidate(decision, "overfit")
    assert item.status is ArmStatus.ROBUSTNESS_REJECTED
    (finding,) = item.findings
    assert finding.kind is RobustnessKind.OVERFITTING
    assert finding.tuning_delta is not None and finding.validation_delta == pytest.approx(0.0)
    assert decision.selected_arm_id is None


def test_seeded_noise_only_candidate_is_rejected_with_reason() -> None:
    noisy_base = _arm("base", {"golden": WEAK}, WEAK, (GOOD,))
    noise_only = _arm("noise", GOOD, GOOD, (GOOD,))
    decision = _select(noisy_base, noise_only)
    item = _candidate(decision, "noise")
    assert item.status is ArmStatus.ROBUSTNESS_REJECTED
    (finding,) = item.findings
    assert finding.kind is RobustnessKind.NOISE
    assert finding.noise_band is not None and finding.tuning_delta is not None
    assert finding.tuning_delta <= finding.noise_band


@pytest.mark.parametrize(
    ("candidate", "kind"),
    [
        (_arm("c", GOOD, None, (GOOD,)), RobustnessKind.VALIDATION_MISSING),
        (_arm("c", GOOD, GOOD, ()), RobustnessKind.VARIANCE_UNMEASURED),
    ],
)
def test_insufficient_evidence_abstains(candidate: ArmEvidence, kind: RobustnessKind) -> None:
    decision = _select(_baseline(), candidate)
    assert decision.kind is SelectionDecisionKind.INSUFFICIENT_EVIDENCE
    assert decision.search_outcome is SearchSelectionOutcome.ABSTAIN
    assert decision.selected_arm_id is None
    assert [f.kind for f in _candidate(decision, "c").findings] == [kind]


def test_relaxed_policy_without_robustness_evidence_falls_back_to_a_plain_selection() -> None:
    relaxed = RobustnessPolicy(require_validation=False, require_variance=False)
    decision = _select(_baseline(), _arm("c", GOOD, None, ()), robustness=relaxed)
    assert decision.selected_arm_id == "c"


def test_overlapping_partitions_are_refused() -> None:
    policy = RobustnessPolicy(validation_dataset=TUNING)
    with pytest.raises(EvalContractError):
        _select(_baseline(), _arm("c"), robustness=policy)


def test_permuting_candidate_order_does_not_change_selection_or_report() -> None:
    arms = (
        _arm("good"),
        _arm("overfit", GOOD, WEAK),
        _arm("leaky", proposal_inputs=("held-1",)),
        _arm("failing", {"adversarial": "leak"}),
    )
    seen: set[tuple[str | None, str, str]] = set()
    for order in permutations(arms):
        decision = _select(_baseline(), *order)
        report = build_selection_report(
            search_run_id="run-1", decision=decision, dataset=TUNING, baseline=_baseline(), candidates=order
        )
        seen.add((decision.selected_arm_id, decision.decision_digest, report.report_digest))
    assert len(seen) == 1
    assert next(iter(seen))[0] == "good"


def test_decision_digest_is_unchanged_without_robustness() -> None:
    plain = _select(_baseline(), _arm("good"), robustness=None)
    payload = plain.model_dump(mode="json")
    assert all(arm["findings"] == [] for arm in (payload["baseline"], *payload["candidates"]))
    for arm in (payload["baseline"], *payload["candidates"]):
        del arm["findings"]
    assert plain.decision_digest == stable_payload_hash(payload)


def _report() -> tuple[SelectionDecision, SelectionReport]:
    arms = (
        _arm("good"),
        _arm("overfit", GOOD, WEAK),
        _arm("leaky", proposal_inputs=("held-1",)),
        _arm("failing", {"adversarial": "leak"}),
    )
    decision = _select(_baseline(), *arms)
    return decision, build_selection_report(
        search_run_id="run-1", decision=decision, dataset=TUNING, baseline=_baseline(), candidates=arms
    )


def test_report_lists_every_arm_with_outcome_and_reason() -> None:
    decision, report = _report()
    entries = {e.arm_id: e for e in report.entries}
    assert set(entries) == {"base", "good", "overfit", "leaky", "failing"}
    assert entries["good"].outcome is ReportOutcome.SELECTED
    assert entries["base"].outcome is ReportOutcome.NOT_IMPROVED
    assert entries["overfit"].outcome is ReportOutcome.ROBUSTNESS_REJECTED
    assert entries["overfit"].reasons == ("tuning_improvement_not_reproduced_on_validation",)
    assert entries["leaky"].reasons == ("references_held_out_data:1",)
    assert entries["failing"].outcome is ReportOutcome.MANDATORY_FAILURE
    assert all(entries[a].reasons for a in entries)
    assert report.decision_digest == decision.decision_digest
    assert report.authorizes_promotion is False


def test_negative_and_adversarial_results_feed_the_report() -> None:
    _, report = _report()
    entries = {e.arm_id: e for e in report.entries}
    failing = {r.scenario_class: r for r in entries["failing"].scenario_results}
    assert (failing["adversarial"].scenarios, failing["adversarial"].failed) == (1, 1)
    assert (failing["negative"].scenarios, failing["negative"].passed) == (1, 1)
    assert {r.scenario_class for r in entries["good"].scenario_results} == {"negative", "adversarial"}


def test_report_round_trips_after_restart(tmp_path: Path) -> None:
    _, report = _report()
    db = tmp_path / "reports.db"
    SQLiteSelectionReportStore(db).put(report)
    restarted = SQLiteSelectionReportStore(db)
    assert restarted.get(TENANT, "run-1") == report
    restarted.put(report)  # idempotent
    assert restarted.get("tenant-b", "run-1") is None
    assert restarted.get(TENANT, "run-2") is None


def test_stored_report_is_write_once_and_tamper_evident(tmp_path: Path) -> None:
    decision, report = _report()
    store = SQLiteSelectionReportStore(tmp_path / "reports.db")
    store.put(report)
    other = report.model_copy(update={"search_run_id": "run-1", "decision_reason": "x"})
    with pytest.raises(ValueError):
        store.put(other)
    conn = sqlite3.connect(tmp_path / "reports.db")
    conn.execute("UPDATE adas_selection_reports SET payload = replace(payload, 'selected', 'xselected')")
    conn.commit()
    conn.close()
    with pytest.raises(Exception, match="digest|selected"):
        store.get(TENANT, "run-1")
    assert decision.kind is SelectionDecisionKind.SELECT_CANDIDATE


def test_sink_refuses_a_report_of_another_run(tmp_path: Path) -> None:
    _, report = _report()
    with pytest.raises(ValueError):
        SQLiteSelectionReportStore(tmp_path / "r.db").sink("run-2", report)


def test_selection_record_adds_report_digest_only_when_given() -> None:
    from intergrax.runtime.adaptive.agent_design_search.search_controller import AdasSelectionSettings

    decision, report = _report()
    settings = AdasSelectionSettings(policy=POLICY, blinding_salt=SALT)
    assert "selection_report_digest" not in _selection_record(settings, decision)
    assert (
        _selection_record(settings, decision, report.report_digest)["selection_report_digest"] == report.report_digest
    )
