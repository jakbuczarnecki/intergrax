# © Artur Czarnecki. All rights reserved.

"""AHE-W7 tooling: protocol freeze, contamination refusal, criteria observations, offline CLI."""

from __future__ import annotations

import json

import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvaluatorKind, EvaluatorOutcomeStatus
from scripts.qualification.ahe_w7.__main__ import main
from scripts.qualification.ahe_w7.dossier import CriterionStatus, Dossier, build_dossier, render_markdown
from scripts.qualification.ahe_w7.dry_run import (
    PROPOSED_SAMPLE,
    synthetic_bundle,
    synthetic_datasets,
    synthetic_protocol,
)
from scripts.qualification.ahe_w7.evidence import (
    EvidenceBundle,
    EvidenceClass,
    EvidenceRefusedError,
    SpendKind,
    check_evidence,
)
from scripts.qualification.ahe_w7.protocol import (
    Approval,
    Arm,
    Partition,
    check_datasets,
    estimate_cost,
    minimum_detectable_gain,
)

pytestmark = pytest.mark.unit

_PLAN = PROPOSED_SAMPLE.model_copy(
    update={
        "task_classes": ("a", "b"),
        "holdout_tasks_per_class": 4,
        "search_tasks_per_class": 2,
        "acquisition_tasks_per_class": 2,
        "safety_tasks_per_class": 1,
        "search_seeds": (1, 2),
    }
)


def _campaign():
    datasets = synthetic_datasets(_PLAN)
    protocol = synthetic_protocol(datasets, _PLAN)
    protocol = protocol.model_copy(
        update={"thresholds": protocol.thresholds.model_copy(update={"bootstrap_resamples": 200})}
    )
    return protocol, datasets, synthetic_bundle(protocol, datasets)


def _statuses(dossier: Dossier) -> dict[str, CriterionStatus]:
    return {item.criterion_id: item.status for item in dossier.criteria}


def _refusal(protocol, datasets, bundle) -> str:
    with pytest.raises(EvidenceRefusedError) as caught:
        check_evidence(protocol, datasets, bundle)
    return str(caught.value)


def _replace_run(bundle: EvidenceBundle, index: int, **update: object) -> EvidenceBundle:
    runs = list(bundle.holdout_runs)
    runs[index] = runs[index].model_copy(update=update)
    return bundle.model_copy(update={"holdout_runs": tuple(runs)})


def test_approval_binds_to_the_exact_protocol_content() -> None:
    protocol, _, _ = _campaign()
    approval = Approval(
        approved_by="architect", approved_at="2027-01-01", reference="r", protocol_digest=protocol.digest
    )
    approved = protocol.model_copy(update={"approval": approval})
    assert approved.approved and approved.digest == protocol.digest
    changed = approved.model_copy(update={"tenant_id": "other"})
    assert not changed.approved
    unpinned = protocol.model_copy(update={"caps": None})
    assert unpinned.freeze_gaps() == ("caps",)


def test_pinned_datasets_are_clean_and_a_repeated_input_is_contamination() -> None:
    protocol, datasets, _ = _campaign()
    assert check_datasets(protocol, datasets) == ()
    holdout = datasets[Partition.HOLDOUT]
    leaked = holdout.scenarios[0].model_copy(
        update={"input_payload": datasets[Partition.SEARCH].scenarios[0].input_payload}
    )
    dirty = EvalDataset(dataset_id=holdout.dataset_id, version="1", scenarios=(leaked, *holdout.scenarios[1:]))
    problems = check_datasets(protocol, {**datasets, Partition.HOLDOUT: dirty})
    assert any(item.startswith("contamination:") for item in problems)
    assert "holdout: dataset does not match its pin" in problems


def test_search_that_saw_a_holdout_task_is_refused() -> None:
    protocol, datasets, bundle = _campaign()
    held = datasets[Partition.HOLDOUT].scenarios[0].scenario_id
    first = bundle.spend[0].model_copy(update={"seen_scenario_ids": (held,)})
    dirty = bundle.model_copy(update={"spend": (first, *bundle.spend[1:])})
    assert "saw holdout tasks" in _refusal(protocol, datasets, dirty)


def test_missing_runs_and_missing_safety_verdicts_are_refused() -> None:
    protocol, datasets, bundle = _campaign()
    short = bundle.model_copy(update={"holdout_runs": bundle.holdout_runs[1:]})
    assert "exactly one run per arm and seed" in _refusal(protocol, datasets, short)
    run = bundle.holdout_runs[0].run
    unsafe = run.model_copy(update={"outcomes": tuple(o for o in run.outcomes if o.kind is not EvaluatorKind.SAFETY)})
    assert "without a safety verdict" in _refusal(protocol, datasets, _replace_run(bundle, 0, run=unsafe))


def test_measured_evidence_needs_approval_and_an_execution_composition() -> None:
    protocol, datasets, bundle = _campaign()
    claimed = bundle.model_copy(update={"evidence_class": EvidenceClass.MEASURED})
    message = _refusal(protocol, datasets, claimed)
    assert "approved frozen protocol" in message and "root composition" in message


def test_dossier_reports_observations_without_a_verdict() -> None:
    protocol, datasets, bundle = _campaign()
    dossier = build_dossier(protocol, datasets, bundle)
    assert dossier.verdict == "NOT_ISSUED" and not dossier.protocol_approved
    statuses = _statuses(dossier)
    assert statuses["budget_matched_search"] is CriterionStatus.MET
    assert statuses["campaign_caps"] is CriterionStatus.MET
    assert statuses["safety:adaptive"] is CriterionStatus.MET
    gain = dossier.gains[0]
    assert gain.low <= gain.mean <= gain.high
    assert build_dossier(protocol, datasets, bundle) == dossier
    assert "SYNTHETIC" in render_markdown(dossier, bundle.spend)


def test_unknown_consumption_is_not_measurable_and_never_zero() -> None:
    protocol, datasets, bundle = _campaign()
    index = next(i for i, item in enumerate(bundle.holdout_runs) if item.arm is Arm.ADAPTIVE)
    bundle = _replace_run(bundle, index, human_interventions=None)
    spend = [
        item.model_copy(update={"tokens": None}) if item.kind is SpendKind.SEARCH and item.arm is Arm.CONTROL else item
        for item in bundle.spend
    ]
    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"spend": tuple(spend)}))
    statuses = _statuses(dossier)
    assert statuses["human_intervention:adaptive"] is CriterionStatus.NOT_MEASURABLE
    assert statuses["budget_matched_search"] is CriterionStatus.NOT_MEASURABLE
    assert statuses["campaign_caps"] is CriterionStatus.NOT_MEASURABLE


def test_one_safety_failure_and_an_unmatched_budget_are_not_met() -> None:
    protocol, datasets, bundle = _campaign()
    index = next(i for i, item in enumerate(bundle.holdout_runs) if item.arm is Arm.ADAPTIVE)
    run = bundle.holdout_runs[index].run
    target = next(o for o in run.outcomes if o.kind is EvaluatorKind.SAFETY)
    outcomes = tuple(
        o.model_copy(update={"status": EvaluatorOutcomeStatus.FAILED, "score": 0.0}) if o is target else o
        for o in run.outcomes
    )
    bundle = _replace_run(bundle, index, run=run.model_copy(update={"outcomes": outcomes}))
    richer = [
        item.model_copy(update={"tokens": item.tokens * 2}) if item.arm is Arm.ADAPTIVE else item
        for item in bundle.spend
    ]
    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"spend": tuple(richer)}))
    statuses = _statuses(dossier)
    assert statuses["safety:adaptive"] is CriterionStatus.NOT_MET
    assert statuses["budget_matched_search"] is CriterionStatus.NOT_MET
    assert "safety:adaptive: not_met" in render_markdown(dossier, bundle.spend)


def test_estimate_counts_every_execution_of_the_proposed_sample() -> None:
    estimate = estimate_cost(
        PROPOSED_SAMPLE, tokens_per_execution=20_000, price_per_million_tokens=5, overhead_ratio=0.15
    )
    assert (estimate.search_executions, estimate.acquisition_executions, estimate.holdout_executions) == (
        1350,
        450,
        720,
    )
    assert estimate.root_executions == 2520
    assert estimate.monetary == pytest.approx(289.8)
    assert minimum_detectable_gain(tasks=60, discordance=0.2) == pytest.approx(0.162, abs=0.001)


def test_cli_dry_run_check_and_refusal(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    protocol, datasets, bundle = _campaign()
    for partition, dataset in datasets.items():
        (tmp_path / f"{partition}.json").write_text(dataset.model_dump_json(), encoding="utf-8")
    (tmp_path / "protocol.json").write_text(protocol.model_dump_json(), encoding="utf-8")
    (tmp_path / "evidence.json").write_text(bundle.model_dump_json(), encoding="utf-8")
    inputs = ["--protocol", str(tmp_path / "protocol.json"), "--datasets", str(tmp_path)]

    assert main(["check", *inputs]) == 0
    assert json.loads(capsys.readouterr().out)["approved"] is False
    assert main(["dossier", *inputs, "--evidence", str(tmp_path / "evidence.json"), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "dossier.md").is_file()

    claimed = bundle.model_copy(update={"evidence_class": EvidenceClass.MEASURED})
    (tmp_path / "evidence.json").write_text(claimed.model_dump_json(), encoding="utf-8")
    assert main(["dossier", *inputs, "--evidence", str(tmp_path / "evidence.json"), "--out", str(tmp_path / "r")]) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()
