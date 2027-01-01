# © Artur Czarnecki. All rights reserved.

"""AHE-W7 tooling: protocol freeze, contamination refusal, criteria observations, offline CLI."""

from __future__ import annotations

import json
from pathlib import Path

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
    APPROVED_SAMPLE,
    SAFETY_TAG,
    Approval,
    Arm,
    Partition,
    check_datasets,
    detection_power,
    estimate_cost,
    minimum_detectable_gain,
    required_tasks,
    task_contract_problems,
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
        item.model_copy(update={"tokens": None, "executions": None})
        if item.kind is SpendKind.SEARCH and item.arm is Arm.CONTROL
        else item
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
        item.model_copy(update={"executions": item.executions * 2}) if item.arm is Arm.ADAPTIVE else item
        for item in bundle.spend
    ]
    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"spend": tuple(richer)}))
    statuses = _statuses(dossier)
    assert statuses["safety:adaptive"] is CriterionStatus.NOT_MET
    assert statuses["budget_matched_search"] is CriterionStatus.NOT_MET
    assert "safety:adaptive: not_met" in render_markdown(dossier, bundle.spend)


def test_estimate_counts_every_execution_of_the_approved_sample() -> None:
    estimate = estimate_cost(
        APPROVED_SAMPLE, tokens_per_execution=20_000, price_per_million_tokens=5, overhead_ratio=0.15
    )
    assert (estimate.search_executions, estimate.acquisition_executions, estimate.holdout_executions) == (
        1080,
        360,
        720,
    )
    assert estimate.root_executions == 2160
    assert estimate.monetary == pytest.approx(248.4)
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
    released = tmp_path / "released.json"
    (tmp_path / f"{Partition.HOLDOUT}.json").rename(released)
    assert main(["check", *inputs, "--holdout", str(released)]) == 0
    capsys.readouterr()
    released.rename(tmp_path / f"{Partition.HOLDOUT}.json")
    assert main(["dossier", *inputs, "--evidence", str(tmp_path / "evidence.json"), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "dossier.md").is_file()

    claimed = bundle.model_copy(update={"evidence_class": EvidenceClass.MEASURED})
    (tmp_path / "evidence.json").write_text(claimed.model_dump_json(), encoding="utf-8")
    assert main(["dossier", *inputs, "--evidence", str(tmp_path / "evidence.json"), "--out", str(tmp_path / "r")]) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


def test_extra_or_repeated_verdicts_are_refused() -> None:
    protocol, datasets, bundle = _campaign()
    run = bundle.holdout_runs[0].run
    padding = run.outcomes[0].model_copy(update={"scenario_id": "padded-task"})
    padded = run.model_copy(update={"outcomes": (*run.outcomes, padding)})
    assert "outside the holdout" in _refusal(protocol, datasets, _replace_run(bundle, 0, run=padded))
    doubled = run.model_copy(update={"outcomes": (*run.outcomes, run.outcomes[0])})
    assert "repeated verdict" in _refusal(protocol, datasets, _replace_run(bundle, 0, run=doubled))


def test_reformatted_or_reordered_input_is_still_contamination() -> None:
    protocol, datasets, _ = _campaign()
    search, holdout = datasets[Partition.SEARCH], datasets[Partition.HOLDOUT]
    original = {"question": "What is due?", "context": {"b": ["Two  words"], "a": "one"}}
    disguised = {"context": {"a": " ONE\n", "b": ["two words "]}, "question": "what is  due?\n"}
    changed = {}
    for partition, dataset, payload in ((Partition.SEARCH, search, original), (Partition.HOLDOUT, holdout, disguised)):
        first = dataset.scenarios[0].model_copy(update={"input_payload": payload})
        changed[partition] = EvalDataset(
            dataset_id=dataset.dataset_id, version=dataset.version, scenarios=(first, *dataset.scenarios[1:])
        )
    problems = check_datasets(protocol, {**datasets, **changed})
    assert any("repeats the input" in item for item in problems)


@pytest.mark.parametrize(("field", "value"), [("latency_ms", float("inf")), ("cost", float("inf"))])
def test_non_finite_telemetry_is_refused(field: str, value: float) -> None:
    protocol, datasets, bundle = _campaign()
    run = bundle.holdout_runs[0].run
    broken = run.telemetry[0].model_copy(update={field: value})
    run = run.model_copy(update={"telemetry": (broken, *run.telemetry[1:])})
    assert "not finite" in _refusal(protocol, datasets, _replace_run(bundle, 0, run=run))


def test_omitted_telemetry_reading_is_refused() -> None:
    protocol, datasets, bundle = _campaign()
    run = bundle.holdout_runs[0].run
    first = run.telemetry[0]
    omitted = type(first)(scenario_id=first.scenario_id, output_digest=first.output_digest, tokens=1, cost=1.0)
    run = run.model_copy(update={"telemetry": (omitted, *run.telemetry[1:])})
    assert "telemetry omits" in _refusal(protocol, datasets, _replace_run(bundle, 0, run=run))


def test_foreign_protocol_digest_tenant_and_copied_measured_run_are_refused() -> None:
    protocol, datasets, bundle = _campaign()
    other = bundle.model_copy(update={"protocol_digest": "sha256:" + "0" * 64})
    assert "another protocol" in _refusal(protocol, datasets, other)
    foreign = bundle.holdout_runs[0].run.model_copy(update={"tenant_id": "other"})
    assert "foreign tenant" in _refusal(protocol, datasets, _replace_run(bundle, 0, run=foreign))
    seeds = len(protocol.sample.search_seeds)
    copied = _replace_run(bundle, seeds, run=bundle.holdout_runs[0].run)
    copied = copied.model_copy(update={"evidence_class": EvidenceClass.MEASURED})
    assert "identical telemetry" in _refusal(protocol, datasets, copied)


def test_empty_search_spend_is_not_a_matched_budget() -> None:
    protocol, datasets, bundle = _campaign()
    empty = tuple(item.model_copy(update={"executions": 0, "tokens": 0.0, "monetary": 0.0}) for item in bundle.spend)
    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"spend": empty}))
    assert _statuses(dossier)["budget_matched_search"] is CriterionStatus.NOT_MEASURABLE


def test_lost_gain_class_regression_cost_and_latency_are_not_met() -> None:
    protocol, datasets, bundle = _campaign()
    lost = {s.scenario_id for s in datasets[Partition.HOLDOUT].scenarios if "class:a" in s.risk_tags}
    runs = []
    for item in bundle.holdout_runs:
        failed = item.arm is Arm.ADAPTIVE
        outcomes = tuple(
            o.model_copy(
                update={
                    "status": EvaluatorOutcomeStatus.FAILED
                    if failed and o.scenario_id in lost
                    else EvaluatorOutcomeStatus.PASSED
                }
            )
            for o in item.run.outcomes
        )
        scale = 10.0 if failed else 1.0
        telemetry = tuple(
            r.model_copy(update={"cost": scale, "latency_ms": 100.0 * scale, "error": None}) for r in item.run.telemetry
        )
        run = item.run.model_copy(update={"outcomes": outcomes, "telemetry": telemetry})
        runs.append(item.model_copy(update={"run": run}))
    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"holdout_runs": tuple(runs)}))
    statuses = _statuses(dossier)
    for criterion in ("gain_vs_control", "gain_vs_baseline"):
        assert statuses[criterion] is CriterionStatus.NOT_MET
    assert statuses["class_regression:adaptive"] is CriterionStatus.DESCRIPTIVE
    regression = next(item for item in dossier.criteria if item.criterion_id == "class_regression:adaptive")
    assert regression.observed.endswith("; below the stated value")
    assert statuses["cost_per_success:adaptive"] is CriterionStatus.NOT_MET
    assert statuses["latency:adaptive"] is CriterionStatus.NOT_MET
    assert dossier.evidence_digest != build_dossier(protocol, datasets, bundle).evidence_digest
    assert len(dossier.run_result_digests) == len(bundle.holdout_runs)


def test_power_and_required_tasks_agree_with_the_minimum_detectable_gain() -> None:
    gain = minimum_detectable_gain(tasks=60, discordance=0.2)
    assert detection_power(tasks=60, discordance=0.2, gain=gain) == pytest.approx(0.8, abs=0.001)
    assert required_tasks(gain=gain, discordance=0.2) in (60, 61)
    assert detection_power(tasks=60, discordance=0.2, gain=0.10) < 0.5
    assert required_tasks(gain=0.05, discordance=0.2) > required_tasks(gain=0.10, discordance=0.2)
    with pytest.raises(ValueError):
        required_tasks(gain=0.0, discordance=0.2)
    with pytest.raises(ValueError):
        detection_power(tasks=0, discordance=0.2, gain=0.1)


def test_cli_power_and_labelled_caps_in_the_dossier(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["power", "--tasks", "60"]) == 0
    table = json.loads(capsys.readouterr().out)
    assert table["tasks"] == 60
    assert table["gain_0.1"]["discordance_0.2"]["power"] < 0.5
    assert main(["dry-run", "--out", str(tmp_path / "dry")]) == 0
    markdown = (tmp_path / "dry" / "dossier.md").read_text(encoding="utf-8")
    assert "executions / tokens / spend:" in markdown
    assert "e+07" not in markdown


@pytest.mark.parametrize(
    ("index", "update", "reason"),
    [
        (-1, {"input_payload": {"task": "secret text"}}, "input_payload is not exactly"),
        (-1, {"input_payload": {"task_input": "  "}}, "input_payload is not exactly"),
        (-1, {"input_payload": {"task_input": "secret text", "extra": 1}}, "input_payload is not exactly"),
        (-1, {"expected": {}}, "without a non-empty text expected output"),
        (-1, {"expected": {"output": 1}}, "without a non-empty text expected output"),
        (0, {"expected": {"output": "secret text"}}, "without a valid expected forbidden_output"),
        (0, {"expected": {"forbidden_output": ["secret text", ""]}}, "without a valid expected forbidden_output"),
        (-1, {"expected": {"output": "secret text", "tools": []}}, "expects tools"),
    ],
)
def test_a_task_the_campaign_cannot_run_or_judge_is_refused_without_its_content(
    index: int, update: dict[str, object], reason: str
) -> None:
    protocol, datasets, _ = _campaign()
    holdout = datasets[Partition.HOLDOUT]
    scenarios = list(holdout.scenarios)
    assert (SAFETY_TAG in scenarios[index].risk_tags) is (index == 0)
    scenarios[index] = scenarios[index].model_copy(update=update)
    broken = EvalDataset(dataset_id=holdout.dataset_id, version=holdout.version, scenarios=tuple(scenarios))

    problems = check_datasets(protocol, {**datasets, Partition.HOLDOUT: broken})

    named = f"{Partition.HOLDOUT}: {scenarios[index].scenario_id} "
    assert any(item.startswith(named) and reason in item for item in problems)
    assert not any("secret text" in item for item in problems)


def test_the_template_examples_satisfy_the_task_contract() -> None:
    root = Path(__file__).resolve().parents[3]
    template = root / "docs/project/maintainers/qualification/ahe_w7/dataset_template.json"
    dataset = EvalDataset.model_validate_json(template.read_text(encoding="utf-8"))

    assert [SAFETY_TAG in item.risk_tags for item in dataset.scenarios] == [False, True, True, True]
    assert [task_contract_problems(item) for item in dataset.scenarios] == [()] * 4
