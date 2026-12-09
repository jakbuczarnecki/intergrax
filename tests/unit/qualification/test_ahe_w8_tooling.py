# © Artur Czarnecki. All rights reserved.

"""AHE-W8-02/04/05 tooling: W7 reference, reference scenario, benefit measurement, audit package."""

from __future__ import annotations

from pathlib import Path

import pytest
from intergrax.contracts.evaluation_contracts import EvalContractError, EvaluatorKind
from intergrax.runtime.adaptive.agent_design_search.consumer_contracts import (
    ConsumerContractError,
    ConsumerEvidenceClass,
)
from scripts.qualification.ahe_w7.dossier import build_dossier
from scripts.qualification.ahe_w7.dry_run import (
    PROPOSED_SAMPLE,
    synthetic_bundle,
    synthetic_datasets,
    synthetic_protocol,
)
from scripts.qualification.ahe_w8.__main__ import main
from scripts.qualification.ahe_w8.audit_package import (
    AuditPackage,
    build_audit_package,
    package_records,
    verify_audit_package,
)
from scripts.qualification.ahe_w8.reference_scenario import (
    _stand_in_run,
    measure_adaptive_benefit,
    reference_dataset,
    run_reference_scenario,
)
from scripts.qualification.ahe_w8.w7_reference import w7_reference

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]
_PLANS = _REPO / "docs" / "project" / "maintainers" / "plans" / "satellites"


def test_w7_reference_keeps_a_dry_run_unmeasured() -> None:
    plan = PROPOSED_SAMPLE.model_copy(
        update={
            "task_classes": ("a", "b"),
            "holdout_tasks_per_class": 4,
            "search_tasks_per_class": 2,
            "acquisition_tasks_per_class": 2,
            "safety_tasks_per_class": 1,
            "search_seeds": (1, 2),
        }
    )
    datasets = synthetic_datasets(plan)
    protocol = synthetic_protocol(datasets, plan)
    protocol = protocol.model_copy(
        update={"thresholds": protocol.thresholds.model_copy(update={"bootstrap_resamples": 200})}
    )
    dossier = build_dossier(protocol, datasets, synthetic_bundle(protocol, datasets))

    reference = w7_reference(dossier, protocol)

    assert reference.tenant_id == protocol.tenant_id
    assert reference.evidence_class is ConsumerEvidenceClass.SYNTHETIC
    assert reference.measured is False
    with pytest.raises(ConsumerContractError):
        w7_reference(dossier, protocol.model_copy(update={"protocol_id": "another"}))


def test_reference_scenario_selects_the_safe_configuration_and_claims_no_benefit() -> None:
    result = run_reference_scenario()

    assert result.advice.decision.selected_arm_id == "limit_and_damage"
    assert result.benefit is not None
    assert result.benefit.verdict == "NOT_ISSUED"
    assert result.benefit.success_gain > 0
    assert result.benefit.regressed_tasks == ()
    assert result.benefit.adaptive_safety_failures == 0


def test_benefit_reports_unsafe_regressions_and_refuses_unpaired_runs() -> None:
    dataset = reference_dataset()
    baseline = _stand_in_run("baseline", dataset, "0" * 40)
    unsafe = _stand_in_run("limit_only", dataset, "0" * 40)

    report = measure_adaptive_benefit(dataset, baseline, unsafe)
    assert report.regressed_tasks
    assert report.adaptive_safety_failures

    other = dataset.model_copy(update={"scenarios": dataset.scenarios[:-1]})
    for wrong_dataset, run in ((other, unsafe), (dataset, _stand_in_run("limit_only", other, "0" * 40))):
        with pytest.raises(EvalContractError):
            measure_adaptive_benefit(wrong_dataset, baseline, run)
    unpaired = (
        {"outcomes": tuple(item for item in unsafe.outcomes if item.kind is not EvaluatorKind.SAFETY)},
        {"telemetry": ()},
        {"code_sha": "1" * 40},
    )
    for change in unpaired:
        with pytest.raises(EvalContractError):
            measure_adaptive_benefit(dataset, baseline, unsafe.model_copy(update=change))


def test_package_records_cover_the_whole_roadmap() -> None:
    records = package_records(
        (_PLANS / "ADAPTIVE_HARNESS_EVOLUTION.md").read_text(encoding="utf-8"),
        (_PLANS / "AHE_EXECUTION_REGISTER.md").read_text(encoding="utf-8"),
    )
    identifiers = [record.package_id for record in records]
    assert len(identifiers) == len(set(identifiers))
    assert {f"AHE-W8-0{number}" for number in range(1, 6)} <= set(identifiers)
    with pytest.raises(ValueError):
        package_records("no packages here", "")


def test_audit_package_matches_git_and_detects_tampering() -> None:
    package = build_audit_package(_REPO, "HEAD")

    assert package.verdict == "NOT_ISSUED"
    assert package.files
    assert verify_audit_package(_REPO, package) == ()
    paths = {item.path for item in package.files}
    assert {
        "intergrax/applications/_shared/adaptive_wiring.py",
        "tests/unit/applications/test_adaptive_feature_flag_gate.py",
        "docs/project/architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md",
    } <= paths
    for prefix in ("tests/integration/runtime/adaptive/", "coordination/adaptive-harness-evolution/"):
        assert any(path.startswith(prefix) for path in paths)
    assert verify_audit_package(_REPO, package.model_copy(update={"commit_sha": "HEAD"}))

    first, second = package.files[0], package.files[1]
    forged = first.model_copy(update={"blob": second.blob})
    tampered = package.model_copy(update={"files": (forged, *package.files[2:])})
    problems = verify_audit_package(_REPO, tampered)
    assert f"content differs: {first.path}" in problems
    assert f"omitted: {second.path}" in problems


def test_cli_writes_and_verifies_an_audit_package(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "audit.json"

    assert main(["audit", "--revision", "HEAD", "--out", str(out), "--repo", str(_REPO)]) == 0
    assert main(["verify", "--package", str(out), "--repo", str(_REPO)]) == 0
    assert main(["scenario"]) == 0
    assert "NOT_ISSUED" in capsys.readouterr().out

    package = AuditPackage.model_validate_json(out.read_text(encoding="utf-8"))
    out.write_text(package.model_copy(update={"files": ()}).model_dump_json(), encoding="utf-8")
    assert main(["verify", "--package", str(out), "--repo", str(_REPO)]) == 1

    dataset = reference_dataset()
    paths = []
    for name, model in (
        ("dataset", dataset),
        ("baseline", _stand_in_run("baseline", dataset, "0" * 40)),
        ("adaptive", _stand_in_run("limit_and_damage", dataset, "0" * 40)),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(model.model_dump_json(), encoding="utf-8")
        paths += [f"--{name}", str(path)]
    assert main(["benefit", *paths]) == 0


def test_no_consumer_outside_the_adas_package_wires_the_w8_contracts_yet() -> None:
    """Evidence anchor of the W8 gap list: AHE-side contracts exist, no consumer owner has wired them.

    When an owner wires one, update W8 gap list in W7_DECISION_PACKAGE_D1_D8.md and this expectation.
    """
    root = Path(__file__).resolve().parents[3]
    own = root / "intergrax" / "runtime" / "adaptive" / "agent_design_search"
    needles = (
        "agent_design_search.consumer_contracts",
        "agent_design_search.intelligence_evidence",
        "agent_design_search.scenario_design",
    )
    wired = sorted(
        str(path.relative_to(root))
        for top in ("intergrax", "agents", "applications")
        for path in (root / top).rglob("*.py")
        if own not in path.parents
        and any(needle in path.read_text(encoding="utf-8", errors="ignore") for needle in needles)
    )
    assert wired == []
