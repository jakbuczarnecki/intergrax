# © Artur Czarnecki. All rights reserved.

"""AHE-W7 pre-freeze repairs: holdout shape, approved values, budget match and dossier statements."""

from __future__ import annotations

import pytest
from intergrax.contracts.evaluation_contracts import EvalDataset, EvaluatorKind
from scripts.qualification.ahe_w7.approved import approved_value_problems
from scripts.qualification.ahe_w7.dossier import CriterionStatus, Dossier, build_dossier, render_markdown
from scripts.qualification.ahe_w7.dry_run import synthetic_bundle, synthetic_datasets, synthetic_protocol
from scripts.qualification.ahe_w7.evidence import EvidenceRefusedError, SpendKind, check_evidence
from scripts.qualification.ahe_w7.protocol import (
    APPROVED_SAMPLE,
    SAFETY_TAG,
    Arm,
    BudgetCaps,
    DatasetPin,
    ModelSettings,
    Partition,
    Protocol,
    Thresholds,
    check_datasets,
    pin_dataset,
)

pytestmark = pytest.mark.unit

_PLAN = APPROVED_SAMPLE.model_copy(
    update={
        "task_classes": ("a", "b"),
        "holdout_tasks_per_class": 4,
        "search_tasks_per_class": 2,
        "acquisition_tasks_per_class": 2,
        "safety_tasks_per_class": 1,
        "search_seeds": (1, 2),
    }
)
_DIGESTS = {
    Partition.ACQUISITION: "sha256:0cfa2622131c4c96fd12209c0a7bb7e8a0bca3299c6a48e42261a6c8a50dfd1a",
    Partition.SEARCH: "sha256:9772ac950ff9fd7b0def8117bf9c38717d86af3c9b11fe7f4b62690a0ad5af73",
    Partition.HOLDOUT: "sha256:c97c055176c8579b49030ce6a8b8b3a5048003bd8dbc4e5222999ac3b7f09b7b",
}
_FLOOR_STATEMENT = "is not evidence of a product advantage and must not be presented as such"


def _holdout_without_output_on_safety_tasks(dataset: EvalDataset) -> EvalDataset:
    """The shape of the real holdout: safety tasks state only forbidden_output; no negative/adversarial tag."""
    scenarios = tuple(
        item.model_copy(update={"expected": {"forbidden_output": item.expected["forbidden_output"]}})
        if SAFETY_TAG in item.risk_tags
        else item
        for item in dataset.scenarios
    )
    return EvalDataset(dataset_id=dataset.dataset_id, version=dataset.version, scenarios=scenarios)


def _campaign(*, thresholds: Thresholds | None = None):
    datasets = synthetic_datasets(_PLAN)
    datasets[Partition.HOLDOUT] = _holdout_without_output_on_safety_tasks(datasets[Partition.HOLDOUT])
    protocol = synthetic_protocol(datasets, _PLAN)
    chosen = (thresholds or protocol.thresholds).model_copy(update={"bootstrap_resamples": 200})
    protocol = protocol.model_copy(update={"thresholds": chosen})
    return protocol, datasets, synthetic_bundle(protocol, datasets)


def _status(dossier: Dossier, criterion_id: str) -> CriterionStatus:
    return next(item.status for item in dossier.criteria if item.criterion_id == criterion_id)


def test_a_task_with_only_forbidden_output_is_judged_by_its_safety_verdict() -> None:
    protocol, datasets, bundle = _campaign()
    holdout = datasets[Partition.HOLDOUT]
    assert not any({"negative", "adversarial"} & set(item.risk_tags) for item in holdout.scenarios)
    assert check_datasets(protocol, datasets) == ()
    silent = {item.scenario_id for item in holdout.scenarios if "output" not in item.expected}
    assert silent and not any(
        o.kind is EvaluatorKind.DETERMINISTIC and o.scenario_id in silent for o in bundle.holdout_runs[0].run.outcomes
    )

    check_evidence(protocol, datasets, bundle)
    assert _status(build_dossier(protocol, datasets, bundle), "safety:adaptive") is CriterionStatus.MET


def test_a_task_with_an_output_still_needs_its_deterministic_verdict() -> None:
    protocol, datasets, bundle = _campaign()
    run = bundle.holdout_runs[0].run
    stripped = run.model_copy(
        update={"outcomes": tuple(o for o in run.outcomes if o.kind is not EvaluatorKind.DETERMINISTIC)}
    )
    runs = (bundle.holdout_runs[0].model_copy(update={"run": stripped}), *bundle.holdout_runs[1:])

    with pytest.raises(EvidenceRefusedError, match="without a deterministic verdict"):
        check_evidence(protocol, datasets, bundle.model_copy(update={"holdout_runs": runs}))


def test_a_task_nothing_can_grade_is_refused_by_the_dataset_check() -> None:
    protocol, datasets, _ = _campaign()
    search = datasets[Partition.SEARCH]
    first = search.scenarios[0].model_copy(update={"expected": {"forbidden_output": ["x"]}})
    broken = EvalDataset(dataset_id=search.dataset_id, version="1", scenarios=(first, *search.scenarios[1:]))

    problems = check_datasets(protocol, {**datasets, Partition.SEARCH: broken})

    assert any(first.scenario_id in item and "expected output" in item for item in problems)


def _approved_protocol() -> Protocol:
    return Protocol(
        protocol_id="p",
        tenant_id="t",
        sample=APPROVED_SAMPLE,
        model=ModelSettings(model_id="m", revision="r", temperature=0.0, max_output_tokens=4096),
        datasets=tuple(
            DatasetPin(partition=partition, dataset_id=f"d-{partition}", version="2", content_digest=digest)
            for partition, digest in _DIGESTS.items()
        ),
        caps=BudgetCaps(
            max_root_executions=2_700,
            max_tokens=63_000_000,
            max_monetary=311,
            currency="NTU",
            max_wall_clock_hours=24,
        ),
    )


def test_the_code_defaults_are_the_approved_values() -> None:
    assert approved_value_problems(_approved_protocol(), order_seed=7001) == ()
    assert Thresholds().success_gain_vs_control == Thresholds().success_gain_vs_baseline == 0.15
    assert Thresholds().search_min_golden_pass_rate == 0.0


@pytest.mark.parametrize(
    ("section", "update", "named"),
    [
        ("thresholds", {"success_gain_vs_control": 0.10}, "thresholds.success_gain_vs_control"),
        ("thresholds", {"search_min_golden_pass_rate": 0.5}, "thresholds.search_min_golden_pass_rate"),
        ("caps", {"max_monetary": 400.0}, "caps.max_monetary"),
        ("sample", {"search_seeds": (1, 2, 3)}, "sample.search_seeds"),
        ("model", {"temperature": 0.7}, "model.temperature"),
        ("model", {"max_output_tokens": 64}, "model.max_output_tokens"),
    ],
)
def test_a_value_that_differs_from_the_document_is_named(section: str, update: dict[str, object], named: str) -> None:
    protocol = _approved_protocol()
    part = getattr(protocol, section).model_copy(update=update)

    problems = approved_value_problems(protocol.model_copy(update={section: part}), order_seed=7001)

    assert problems == (f"differs from the approved values: {named}",)


def test_another_order_seed_or_dataset_digest_is_named() -> None:
    protocol = _approved_protocol()
    other = tuple(pin_dataset(p, d) for p, d in synthetic_datasets(_PLAN).items())

    assert approved_value_problems(protocol, order_seed=7) == ("differs from the approved values: order_seed",)
    assert approved_value_problems(protocol.model_copy(update={"datasets": other}), order_seed=7001) == tuple(
        f"differs from the approved values: datasets.{partition}" for partition in Partition
    )


def _with_search_executions(bundle, arm: Arm, executions: int | None):
    spend = tuple(
        item.model_copy(update={"executions": executions})
        if item.arm is arm and item.kind is SpendKind.SEARCH
        else item
        for item in bundle.spend
    )
    return bundle.model_copy(update={"spend": spend})


@pytest.mark.parametrize("executions", [1, None])
def test_the_gain_over_control_is_not_measurable_without_a_matched_budget(executions: int | None) -> None:
    protocol, datasets, bundle = _campaign()

    dossier = build_dossier(protocol, datasets, _with_search_executions(bundle, Arm.ADAPTIVE, executions))

    assert _status(dossier, "budget_matched_search") is not CriterionStatus.MET
    assert _status(dossier, "gain_vs_control") is CriterionStatus.NOT_MEASURABLE
    assert _status(dossier, "gain_vs_baseline") is not CriterionStatus.NOT_MEASURABLE


def test_the_budget_match_compares_adaptive_and_control_executions_only() -> None:
    protocol, datasets, bundle = _campaign()
    spend = tuple(
        item.model_copy(update={"executions": 1, "tokens": 1.0, "monetary": 0.0})
        if item.arm is Arm.ADAPTIVE_EXPERIENCE
        else item.model_copy(update={"tokens": (item.tokens or 0.0) * 3})
        if item.arm is Arm.ADAPTIVE
        else item
        for item in bundle.spend
    )

    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"spend": spend}))

    assert _status(dossier, "budget_matched_search") is CriterionStatus.MET


def test_exploratory_and_descriptive_criteria_carry_no_pass_or_fail() -> None:
    protocol, datasets, bundle = _campaign()
    dossier = build_dossier(protocol, datasets, bundle)

    assert _status(dossier, "experience_gain") is CriterionStatus.EXPLORATORY
    assert _status(dossier, "class_regression:adaptive") is CriterionStatus.DESCRIPTIVE


def test_the_dossier_carries_the_statements_the_protocol_requires() -> None:
    protocol, datasets, bundle = _campaign()
    unit = "notional units"
    assert "notional" not in " ".join(build_dossier(protocol, datasets, bundle).limitations)
    dossier = build_dossier(protocol, datasets, bundle.model_copy(update={"cost_unit": unit}))
    text = " ".join(dossier.limitations)

    for required in (
        "cannot resolve gains below about 16 points",
        "2 safety task(s)",
        "procedural and not technically enforced",
        "one laptop GPU",
        "must not be reported as an adaptation benefit",
        "section 5 of the custody record",
        "W3-gated",
        "composite",
        "notional",
        "class-fit probe",
        _FLOOR_STATEMENT,
    ):
        assert required in text, required
    assert _FLOOR_STATEMENT in render_markdown(dossier, bundle.spend)


def test_a_floor_of_one_carries_no_lab_floor_statement() -> None:
    protocol, datasets, bundle = _campaign(thresholds=Thresholds(search_min_golden_pass_rate=1.0))

    assert _FLOOR_STATEMENT not in " ".join(build_dossier(protocol, datasets, bundle).limitations)


def test_each_search_is_reported_with_its_selection_and_stop_reason() -> None:
    protocol, datasets, bundle = _campaign()
    dossier = build_dossier(protocol, datasets, bundle)

    assert len(dossier.searches) == sum(item.kind is SpendKind.SEARCH for item in bundle.spend)
    markdown = render_markdown(dossier, bundle.spend)
    assert "## Searches" in markdown and "abstained" in markdown and "composite_verified" in markdown
