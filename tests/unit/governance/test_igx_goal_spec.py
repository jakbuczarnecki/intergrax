# © Artur Czarnecki. All rights reserved.
"""Goal completeness against a pinned Delivery Specification: scope, import/export, drift, closing."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 100000.0
REPO = Path(__file__).resolve().parents[3]
SPEC = """# Spec

## Part

#### AFS-A-01 First task
- **Depends:** none (X before AFS-A-03)
- **Acceptance:** first is accepted.

#### AFS-A-02 Second task
- **Depends:** AFS-A-01; soft: AFS-A-03
- **Acceptance:** second is accepted.

#### AFS-A-03 Third task
- **Depends:** AFS-A-01, AFS-A-02 for rows they close
- **Acceptance:** third is accepted.
"""
PLAN = """# plan
Specification: docs/spec.md

- [x] AFS-A-01 first package
- [x] local cleanup
- [x] AFS-A-02 and AFS-A-03 together
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "spec.md").write_text(SPEC, encoding="utf-8")
    (tmp_path / "plan.md").write_text(PLAN, encoding="utf-8")
    return tmp_path


def _probes(valid: bool = True) -> rc.Probes:
    return rc.Probes(now=NOW, evidence_valid=lambda c: valid)


def _import(root: Path, **kw) -> dict:
    return goal.import_plan("g", root / "plan.md", "s1", root, NOW, **kw)


def _finish_spec(rec: dict) -> None:
    for item in rec["items"]:
        if item.get("spec_task"):
            item["state"] = "done"
    for crit in rec["acceptance"]:
        goal.mark_criterion(rec, crit["id"], met_sha="a" * 40, now=NOW)


def test_real_specification_is_read_deterministically() -> None:
    text = (REPO / "docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md").read_text(
        encoding="utf-8"
    )
    tasks = {t["id"]: t for t in goal.spec_tasks(text)}
    assert len(tasks) == text.count("\n#### AFS-") and len(tasks) >= 90
    assert tasks["AFS-W2-02"]["after"] == [] and "closed hunks" in tasks["AFS-W2-02"]["acceptance"]
    assert tasks["AFS-W2-03"]["after"] == ["AFS-W3-14", "AFS-W3-15"]
    assert all(t["acceptance"] for t in tasks.values())


def test_spec_tasks_dependencies_skip_prose_and_soft(root: Path) -> None:
    tasks = {t["id"]: t["after"] for t in goal.spec_tasks(SPEC)}
    assert tasks == {"AFS-A-01": [], "AFS-A-02": ["AFS-A-01"], "AFS-A-03": ["AFS-A-01", "AFS-A-02"]}


def test_import_pins_the_specification_and_derives_scope(root: Path) -> None:
    rec = _import(root)
    pin = goal.spec_pins(rec)[0]
    assert pin["path"] == "docs/spec.md" and pin["blob"] == goal.pin_spec("docs/spec.md", root)["blob"]
    spec_items = {i["id"]: i for i in rec["items"] if i.get("spec_task")}
    assert set(spec_items) == {"AFS-A-01", "AFS-A-02", "AFS-A-03"}
    assert spec_items["AFS-A-03"]["after"] == ["AFS-A-01", "AFS-A-02"]
    assert {c["id"] for c in rec["acceptance"]} == {f"AFS-A-0{n}:acc" for n in (1, 2, 3)}
    covers = {i["title"]: i["covers"] for i in rec["items"] if i.get("covers")}
    assert covers == {
        "AFS-A-01 first package": ["AFS-A-01"],
        "AFS-A-02 and AFS-A-03 together": ["AFS-A-02", "AFS-A-03"],  # one step covers several tasks
    }


def test_all_plan_checkboxes_done_does_not_close_a_spec_pinned_goal(root: Path) -> None:
    rec = _import(root)
    assert all(i["state"] == "done" for i in rec["items"] if "plan_key" in i)
    decision = rc.reconcile(rec, _probes())
    assert decision.outcome == "continue" and set(decision.items) == {"AFS-A-01"}  # spec task still open
    for item in rec["items"]:
        item["state"] = "done"
    assert rc.reconcile(rec, _probes()).outcome == "verify-goal"  # criteria are open


def test_goal_closes_only_with_every_spec_item_and_criterion_met(root: Path) -> None:
    rec = _import(root)
    _finish_spec(rec)
    assert rc.reconcile(rec, _probes()).outcome == "close"
    assert rc.reconcile(rec, _probes(valid=False)).outcome == "verify-goal"  # evidence no longer valid
    goal.mark_criterion(rec, "AFS-A-02:acc", ref="operator", reason="x")
    assert rc.reconcile(rec, _probes()).outcome == "close"  # an explicit supersede is a recorded decision


def test_plain_plan_keeps_the_checkbox_rule(root: Path) -> None:
    (root / "plan.md").write_text("# plan\n\n- [x] one\n- [x] two\n", encoding="utf-8")
    rec = _import(root)
    assert not goal.spec_pins(rec) and not rec["acceptance"]
    assert rc.reconcile(rec, _probes()).outcome == "verify-goal"
    assert rc._judge(rec, root, NOW, False)[1] is True  # closed on every step [x], as before


def test_deleting_or_rewording_a_plan_step_keeps_spec_items_criteria_and_dependencies(root: Path) -> None:
    rec = _import(root)
    dependent = next(i for i in rec["items"] if i["title"] == "local cleanup")
    covering = next(i for i in rec["items"] if i["title"] == "AFS-A-01 first package")
    dependent["after"] = [covering["id"]]
    (root / "plan.md").write_text(
        "# plan\nSpecification: docs/spec.md\n\n- [x] local cleanup\n- [ ] reworded\n", encoding="utf-8"
    )
    removed = rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    assert removed == []  # nothing dropped: the dependency moved to the spec task the removed step covered
    assert dependent["after"] == ["AFS-A-01"]
    assert {i["id"] for i in rec["items"] if i.get("spec_task")} == {"AFS-A-01", "AFS-A-02", "AFS-A-03"}
    assert len(rec["acceptance"]) == 3 and rec["items"][-1]["title"] == "reworded"
    assert rc.reconcile(rec, _probes()).outcome == "continue"


def test_export_import_round_trip_keeps_specification_revision_and_dependencies(root: Path) -> None:
    rec = _import(root)
    first = next(i for i in rec["items"] if i["title"] == "local cleanup")
    other = next(i for i in rec["items"] if i["title"] == "AFS-A-02 and AFS-A-03 together")
    first["after"] = [other["id"], "AFS-A-01"]
    out = root / "exported.md"
    goal.export_plan(rec, out, root)
    text = out.read_text(encoding="utf-8")
    assert "Specification: docs/spec.md" in text and f"Specification-Revision: {goal.spec_pins(rec)[0]['blob']}" in text
    back = goal.import_plan("g", out, "s1", root, NOW)
    assert goal.spec_pins(back)[0]["blob"] == goal.spec_pins(rec)[0]["blob"] and "spec_drift" not in back
    assert {i["id"] for i in back["items"]} == {i["id"] for i in rec["items"]}  # no spec task twice, none lost
    new_first = next(i for i in back["items"] if i["id"] == first["id"])
    assert new_first["after"] == first["after"]
    assert [c["id"] for c in back["acceptance"]] == [c["id"] for c in rec["acceptance"]]


def test_import_at_another_revision_surfaces_drift_and_blocks_closing(root: Path) -> None:
    rec = _import(root)
    out = root / "exported.md"
    goal.export_plan(rec, out, root)
    (root / "docs" / "spec.md").write_text(
        SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n", encoding="utf-8"
    )
    back = goal.import_plan("g", out, "s1", root, NOW)
    assert back["spec_drift"]["why"] == "revision" and back["spec_drift"]["pinned"] == goal.spec_pins(rec)[0]["blob"]


def test_changed_revision_is_surfaced_not_adopted_until_spec_sync(root: Path) -> None:
    rec = _import(root)
    _finish_spec(rec)
    for item in rec["items"]:
        item["state"] = "done"
    (root / "docs" / "spec.md").write_text(
        SPEC.replace("second is accepted.", "second is accepted and audited.")
        + "\n#### AFS-A-04 Fourth\n- **Depends:** AFS-A-03\n- **Acceptance:** fourth.\n",
        encoding="utf-8",
    )
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))  # re-import at the new revision
    assert goal.check_spec_drift(rec, root)["why"] == "revision"
    assert "AFS-A-04" not in {i["id"] for i in rec["items"]}  # not adopted silently
    decision = rc.reconcile(rec, _probes())
    assert decision.outcome == "verify-goal" and decision.derive == ["spec-sync"]
    assert any("SPECIFICATION CHANGED" in line for line in rc.digest(rec))

    assert goal.sync_spec(rec, root, NOW) == {"reopened": ["AFS-A-02"]}
    assert "spec_drift" not in rec
    states = {c["id"]: c["state"] for c in rec["acceptance"]}
    assert states["AFS-A-02:acc"] == "superseded" and states["AFS-A-04:acc"] == "open"
    assert next(i for i in rec["items"] if i["id"] == "AFS-A-02")["state"] == "ready"
    assert next(i for i in rec["items"] if i["id"] == "AFS-A-04")["after"] == ["AFS-A-03"]
    assert rc.reconcile(rec, _probes()).outcome == "continue"  # the changed and the new task are open again


def test_unreadable_structure_binds_the_goal_to_one_scope_criterion(root: Path) -> None:
    (root / "docs" / "spec.md").write_text("# Free text specification\n\nNo task blocks.\n", encoding="utf-8")
    rec = _import(root)
    assert [i["id"] for i in rec["items"] if i.get("spec_task")] == [goal.SCOPE_ITEM]
    assert [c["id"] for c in rec["acceptance"]] == [f"{goal.SCOPE_ITEM}:acc"]


def test_open_with_spec_creates_the_scope_and_spec_sync_is_a_cli_verb(root: Path, tmp_path: Path, monkeypatch) -> None:
    gdir = tmp_path / "goals"
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    args = ["--root", str(root)]
    assert goal.main(["open", "g1", "--session", "s1", "--spec", "docs/spec.md", *args]) == goal.OK
    rec = goal.load(gdir, "g1")
    assert len(rec["items"]) == 3 and len(rec["acceptance"]) == 3 and goal.spec_pins(rec)
    (root / "docs" / "spec.md").write_text(
        SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n", encoding="utf-8"
    )
    assert goal.main(["spec-sync", "g1", "--session", "s1", "--epoch", "1", *args]) == goal.OK
    assert len(goal.load(gdir, "g1")["items"]) == 4
