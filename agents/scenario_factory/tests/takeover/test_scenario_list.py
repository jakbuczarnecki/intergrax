# © Artur Czarnecki. All rights reserved.

"""SFP-S15-01: the list agrees with the repository and refuses a new scenario without a factory record."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.scenario_factory.canonical import CanonicalizationError
from agents.scenario_factory.contracts import BusinessScenarioSpecification
from agents.scenario_factory.takeover import scenario_list as s
from agents.scenario_factory.tests.ref1_fixtures import build

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[4]
_NEW = f"{s.PACKAGE_ROOT}/brand_new_claims_handling"


def _listed() -> s.ScenarioList:
    return s.load_list(_REPO / s.LIST_FILE)


def _copy_repository(tmp_path: Path) -> Path:
    """A repository skeleton with the folders and description files the check looks at."""
    listed = _listed()
    for row in listed.rows:
        (tmp_path / row.path).mkdir(parents=True, exist_ok=True)
        (tmp_path / row.path / "placeholder.md").write_text("x\n", encoding="utf-8")
        for source in row.description_sources:
            shutil.copy(_REPO / source, tmp_path / source)
        if row.factory_record:
            target = tmp_path / row.factory_record
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(_REPO / row.factory_record, target)
    return tmp_path


def _with_row(listed: s.ScenarioList, **changes: object) -> s.ScenarioList:
    row = s.ScenarioRow.model_validate(
        {
            "path": _NEW,
            "kind": "BUSINESS_SCENARIO",
            "disposition": "TAKE_OVER",
            "reason": "new",
            "order": 1 + max(r.order or 0 for r in listed.rows),
            "state": "HOLDS_CODE",
            "description_sources": [],
            "missing": [],
            "factory_record": None,
            **changes,
        }
    )
    return listed.model_copy(update={"rows": (*listed.rows, row)})


def _add_folder(repo: Path, path: str = _NEW) -> None:
    (repo / path).mkdir(parents=True)
    (repo / path / "run.py").write_text("\n", encoding="utf-8")


def test_the_list_matches_the_repository() -> None:
    assert s.check_scenario_list(_REPO, _listed()) == []


def test_every_package_and_host_has_a_row_and_a_reason() -> None:
    listed = _listed()

    assert {row.path for row in listed.rows} == s.repository_folders(_REPO)
    assert all(row.reason for row in listed.rows)


def test_the_eight_mandatory_scenarios_are_generated_and_payment_recovery_is_first() -> None:
    generated = sorted((r for r in _listed().rows if r.disposition == "GENERATE"), key=lambda r: r.order or 0)

    assert {row.path for row in generated} == set(s.MANDATORY)
    assert len(s.MANDATORY) == 8
    assert generated[0].path.endswith("/enterprise_payment_uncertainty_recovery")


def test_the_operator_signature_is_left_empty_and_the_page_says_so() -> None:
    listed = _listed()

    assert listed.operator_signature.signed_by is None
    assert listed.operator_signature.signed_on is None
    assert "NOT SIGNED" in (_REPO / s.PAGE_FILE).read_text(encoding="utf-8")


def test_the_page_is_rendered_from_the_list() -> None:
    assert (_REPO / s.PAGE_FILE).read_text(encoding="utf-8") == s.render_page(_listed())


def test_a_new_folder_that_is_not_listed_is_refused(tmp_path: Path) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)

    assert [p for p in s.check_scenario_list(repo, _listed()) if p.startswith(f"{_NEW}: not on the list")]


def test_a_new_business_scenario_without_a_factory_record_is_refused(tmp_path: Path) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)

    problems = s.check_scenario_list(repo, _with_row(_listed()))

    assert len(problems) == 1
    assert "no factory record (HP-10)" in problems[0]


@pytest.mark.parametrize("kind", ["TOOL", "PLATFORM_PROOF"])
def test_a_new_folder_cannot_excuse_itself_by_its_kind(tmp_path: Path, kind: str) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)
    listed = _with_row(_listed(), kind=kind, disposition="LEFT_OUT", order=None)

    assert "HP-10" in " ".join(s.check_scenario_list(repo, listed))


@pytest.mark.parametrize(
    "decision",
    [f"{s.DECISION_DIR}OD-SFX-99.md", f"{s.DECISION_DIR}../SFX_INDEX.md", "README.md"],
)
def test_an_excuse_needs_an_existing_operator_decision(tmp_path: Path, decision: str) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)
    (repo / s.DECISION_DIR).mkdir(parents=True, exist_ok=True)
    (repo / s.LIST_DIR / "SFX_INDEX.md").write_text("x\n", encoding="utf-8")
    (repo / "README.md").write_text("x\n", encoding="utf-8")
    listed = _with_row(_listed(), kind="TOOL", disposition="LEFT_OUT", order=None, decision_ref=decision)

    assert "HP-10" in " ".join(s.check_scenario_list(repo, listed))


def _specification_file(repo: Path, slug: str) -> str:
    record = build(BusinessScenarioSpecification, scenario_slug=slug)
    relative = f"{s.LIST_DIR}/new_record.json"
    (repo / relative).parent.mkdir(parents=True, exist_ok=True)
    (repo / relative).write_text(record.model_dump_json(), encoding="utf-8")
    return relative


def test_a_new_business_scenario_with_its_factory_record_passes(tmp_path: Path) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)
    record = _specification_file(repo, "brand_new_claims_handling")

    assert s.check_scenario_list(repo, _with_row(_listed(), factory_record=record)) == []


def test_the_record_of_another_scenario_is_refused(tmp_path: Path) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)
    record = _specification_file(repo, "some_other_scenario")

    problems = s.check_scenario_list(repo, _with_row(_listed(), factory_record=record))

    assert "belongs to scenario" in " ".join(problems)


@pytest.mark.parametrize("content", ["not json", "{}", '{"schema_version": "sfx.business_scenario_specification.v1"}'])
def test_a_malformed_record_is_refused(tmp_path: Path, content: str) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)
    record = _specification_file(repo, "brand_new_claims_handling")
    (repo / record).write_text(content, encoding="utf-8")

    assert s.check_scenario_list(repo, _with_row(_listed(), factory_record=record))


def test_a_record_changed_after_sealing_is_refused(tmp_path: Path) -> None:
    repo = _copy_repository(tmp_path)
    _add_folder(repo)
    record = _specification_file(repo, "brand_new_claims_handling")
    data = json.loads((repo / record).read_text(encoding="utf-8"))
    data["title"] = "changed by hand"
    (repo / record).write_text(json.dumps(data), encoding="utf-8")

    assert "changed after sealing" in " ".join(s.check_scenario_list(repo, _with_row(_listed(), factory_record=record)))


def test_a_removed_mandatory_scenario_and_a_stale_row_are_reported(tmp_path: Path) -> None:
    repo = _copy_repository(tmp_path)
    shutil.rmtree(repo / s.MANDATORY[-1])

    problems = " ".join(s.check_scenario_list(repo, _listed()))

    assert "listed but not in the repository" in problems


def test_unknown_members_of_the_list_are_rejected(tmp_path: Path) -> None:
    data = json.loads((_REPO / s.LIST_FILE).read_text(encoding="utf-8"))
    data["rows"][0]["approved"] = True
    file = tmp_path / "list.json"
    file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises((ValidationError, CanonicalizationError)):
        s.load_list(file)
