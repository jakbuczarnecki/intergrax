# © Artur Czarnecki. All rights reserved.
"""Goal completeness against a pinned Delivery Specification: scope, import/export, drift, closing."""

from __future__ import annotations

import copy
import itertools
import json
import re
import shlex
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
    active = [t for t in tasks.values() if not t["withdrawn"]]
    assert len(tasks) == 111 and len(active) == 109  # the specification's own task accounting
    assert sorted(i for i, t in tasks.items() if t["withdrawn"]) == ["AFS-W3G-03", "AFS-W4E-02"]
    assert sum(1 for i in tasks if i.startswith("AFS-W7-") and 8 <= int(i[-2:]) <= 20) == 13  # parametric: 13 units
    assert tasks["AFS-W2-02"]["after"] == [] and "closed hunks" in tasks["AFS-W2-02"]["acceptance"]
    # ``soft:``: ordering only, never a hard predecessor
    soft_only = ("AFS-W2-03", "AFS-W7-21", "AFS-W7-11", "AFS-G2-01", "AFS-W6-11")
    assert {i: tasks[i]["after"] for i in soft_only} == {i: [] for i in soft_only}
    assert tasks["AFS-W2-03"]["soft"] == ["AFS-W3-14", "AFS-W3-15"]
    assert tasks["AFS-W7-21"]["soft"] == [f"AFS-W7-{n:02d}" for n in range(5, 21)]
    # the parametric block's own dependency, then the unit's table row
    assert tasks["AFS-W7-11"]["soft"] == ["AFS-W7-04", "AFS-W2-02", *(f"AFS-W5-0{n}" for n in (3, 4, 5, 6, 8))]
    # the hard edges the specification still states are read as such
    assert {i: t["after"] for i, t in tasks.items() if t["after"]} == {
        "AFS-W8-06": ["AFS-W8-05", "AFS-W7-22"],
        "AFS-W8-07": ["AFS-W8-06"],
        "AFS-W8-08": ["AFS-W8-06", "AFS-W8-07"],
    }
    assert all(t["acceptance"] for t in active)  # never the title instead
    # nothing silently dropped: a prerequisite the grammar cannot read would be reported; the specification has none
    assert {i: t["unreadable"] for i, t in tasks.items() if t["unreadable"]} == {}
    stage = {i for i in tasks if i.startswith(("AFS-W3-", "AFS-W3G-")) and not tasks[i]["withdrawn"]}
    assert stage <= set(tasks["AFS-G2-01"]["soft"])  # every active task of both stages
    assert "AFS-W3G-03" not in tasks["AFS-G2-01"]["soft"]  # a withdrawn task is never a dependency
    assert {"AFS-W2-10", "AFS-W2-12"} <= set(tasks["AFS-G2-01"]["soft"])
    assert tasks["AFS-W6-11"]["soft"] == [
        f"AFS-{n}"
        for n in "W6-04 W5-01 W5-03 W5-04 W5-06 W2-02 W6-02 W6-10 W6-09 W5-12 W2-03 W6-05 W6-06 W6-01".split()
    ]


GRAMMAR = """# S

#### X-01 One
- **Acceptance:** one.

#### X-02 .. X-04 Many
- **Depends:** X-01 plus the rows below
- **Acceptance:** many.

| ID | Prerequisites |
|---|---|
| X-03 | X-01..02 |

#### X-05 Gone – WITHDRAWN
- **Status:** WITHDRAWN (decision).

#### X-06 Without acceptance
- **Depends:** X-05, X-01..X-09, OD-1 note
"""


def test_spec_grammar_ranges_withdrawn_and_unreadable_dependencies() -> None:
    tasks = {t["id"]: t for t in goal.spec_tasks(GRAMMAR)}
    assert list(tasks) == [f"X-0{n}" for n in range(1, 7)]
    assert tasks["X-02"]["after"] == ["X-01"] and tasks["X-03"]["after"] == ["X-01", "X-02"]
    assert tasks["X-05"]["withdrawn"] and not tasks["X-06"]["acceptance"]  # no title fallback
    assert tasks["X-06"]["after"] == ["X-01", "X-02", "X-03", "X-04"]
    # a segment naming only another family's id, withdrawn and unknown ids: reported, not dropped
    assert tasks["X-06"]["unreadable"] == ["OD-1 note", "X-05", "X-07", "X-08", "X-09"]


def test_withdrawn_is_no_scope_and_a_task_without_acceptance_is_a_defect_until_the_spec_states_it(root: Path) -> None:
    _spec_v(root, GRAMMAR)
    (root / "plan.md").write_text("# plan\nSpecification: docs/spec.md\n\n- [x] one\n", encoding="utf-8")
    rec = _import(root)
    items = {i["id"]: i for i in rec["items"] if i.get("spec_task")}
    assert set(items) == {"X-01", "X-02", "X-03", "X-04", "X-06"}  # X-05 is withdrawn: never an item an executor gets
    assert {c["id"] for c in rec["acceptance"]} == {f"X-0{n}:acc" for n in (1, 2, 3, 4)}
    assert items["X-06"]["criteria"] == []
    assert items["X-06"]["spec_unmet"] == ["OD-1 note", "X-05", "X-07", "X-08", "X-09"]
    _spec_v(root, "# S\n\n#### X-01 One\n- **Depends:** none\n")
    rec = _import(root)
    assert rec["spec_drift"]["why"] == "defect" and not rec["acceptance"] and not _closable(rec)
    _spec_v(root, "# S\n\n#### X-01 One\n- **Acceptance:** one.\n")
    goal.sync_spec(rec, root, NOW)
    assert next(i for i in rec["items"] if i["id"] == "X-01")["criteria"] == ["X-01:acc"] and "spec_drift" not in rec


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


def test_spec_sync_reopens_a_delivered_but_unaccepted_item(root: Path) -> None:
    rec = _import(root)
    _finish_spec(rec)
    for item in rec["items"]:
        item["state"] = "delivered"
    (root / "docs" / "spec.md").write_text(SPEC.replace("second is accepted.", "second is audited."), encoding="utf-8")
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    assert goal.sync_spec(rec, root, NOW)["reopened"] == ["AFS-A-02"]
    assert {i["id"]: i["state"] for i in rec["items"]}["AFS-A-02"] == "ready"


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
    assert rc.digest(rec)[1].startswith("SPECIFICATION DRIFT (revision)")  # line 2: it survives the SessionStart cut

    assert goal.sync_spec(rec, root, NOW) == {
        "reopened": ["AFS-A-02"],
        "unreadable": [],
        "removed": [],
        "ambiguous": [],
    }
    assert "spec_drift" not in rec
    states = {c["id"]: c["state"] for c in rec["acceptance"]}
    assert states["AFS-A-02:acc"] == "superseded" and states["AFS-A-04:acc"] == "open"
    assert next(i for i in rec["items"] if i["id"] == "AFS-A-02")["state"] == "ready"
    assert next(i for i in rec["items"] if i["id"] == "AFS-A-04")["after"] == ["AFS-A-03"]
    assert rc.reconcile(rec, _probes()).outcome == "continue"  # the changed and the new task are open again


def test_unreadable_structure_binds_the_goal_to_one_scope_criterion(root: Path) -> None:
    (root / "docs" / "spec.md").write_text("# Free text specification\n\nNo task blocks.\n", encoding="utf-8")
    rec = _import(root)
    assert [i["id"] for i in rec["items"] if i.get("spec_task")] == [goal.scope_id("docs/spec.md")]
    assert [c["id"] for c in rec["acceptance"]] == [f"{goal.scope_id('docs/spec.md')}:acc"]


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


def _spec_v(root: Path, text: str) -> None:
    (root / "docs" / "spec.md").write_text(text, encoding="utf-8")


def test_second_acceptance_change_is_not_dropped_by_the_second_sync(root: Path) -> None:
    rec = _import(root)
    _finish_spec(rec)
    for n, text in enumerate(("second is accepted and audited.", "second is accepted, audited and signed."), 2):
        _spec_v(root, SPEC.replace("second is accepted.", text))
        assert goal.sync_spec(rec, root, NOW) == {
            "reopened": ["AFS-A-02"],
            "unreadable": [],
            "removed": [],
            "ambiguous": [],
        }, n
        item = next(i for i in rec["items"] if i["id"] == "AFS-A-02")
        assert item["state"] == "ready"  # open again after every accepted change
        item["state"] = "done"
    live = [c for c in rec["acceptance"] if c["id"].startswith("AFS-A-02:acc") and c["state"] != "superseded"]
    assert [c["check"]["value"] for c in live] == ["second is accepted, audited and signed."]
    assert len(goal.spec_pins(rec)) == 1 and "spec_drift" not in rec
    _spec_v(root, SPEC)  # back to the first text: a new criterion, never a duplicate id
    assert goal.sync_spec(rec, root, NOW) == {
        "reopened": ["AFS-A-02"],
        "unreadable": [],
        "removed": [],
        "ambiguous": [],
    }
    assert len({c["id"] for c in rec["acceptance"]}) == len(rec["acceptance"])


def test_sync_adds_a_dependency_new_to_an_existing_task(root: Path) -> None:
    rec = _import(root)
    _spec_v(root, SPEC.replace("- **Depends:** none (X before AFS-A-03)", "- **Depends:** AFS-A-03"))
    goal.sync_spec(rec, root, NOW)  # a cycle (A-01 after A-03 after A-01) is left out, never accepted
    assert next(i for i in rec["items"] if i["id"] == "AFS-A-01")["after"] == []
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n")
    goal.sync_spec(rec, root, NOW)
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Depends:** AFS-A-01\n- **Acceptance:** fourth.\n")
    goal.sync_spec(rec, root, NOW)
    assert next(i for i in rec["items"] if i["id"] == "AFS-A-04")["after"] == ["AFS-A-01"]


def test_two_specifications_without_task_blocks_get_two_scope_items(root: Path) -> None:
    (root / "docs" / "other.md").write_text("free text\n", encoding="utf-8")
    _spec_v(root, "free text\n")
    rec = _import(root)
    goal.sync_spec(rec, root, NOW, adopt="docs/other.md")
    scopes = [i["id"] for i in rec["items"] if i.get("spec_task")]
    assert len(scopes) == 2 and len(set(scopes)) == 2


def test_merge_never_leaves_an_unknown_dependency_and_keeps_other_work_enforced(root: Path) -> None:
    rec = _import(root)
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n")  # drifted: the record lacks A-04
    (root / "plan.md").write_text(
        PLAN + "- [ ] new work\n  <!-- igx-after: AFS-A-04 -->\n- [ ] independent work\n", encoding="utf-8"
    )
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    ids = {i["id"] for i in rec["items"]}
    assert all(set(i["after"]) <= ids for i in rec["items"])
    work = next(i for i in rec["items"] if i["title"] == "new work")
    assert work["unmet_after"] == ["AFS-A-04"]  # kept as an explicit marker, not dropped
    assert goal.check_spec_drift(rec, root)["why"] == "revision"
    decision = rc.reconcile(rec, _probes())
    assert decision.outcome == "continue" and "AFS-A-01" in decision.items  # no contradiction: work stays enforced
    goal.sync_spec(rec, root, NOW)
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))  # the unmet edge is re-derived at the next merge
    goal.check_spec_drift(rec, root)
    assert work["after"] == ["AFS-A-04"] and "unmet_after" not in work and "spec_drift" not in rec


def test_removed_step_covering_an_unknown_task_leaves_the_dependent_marked_not_broken(root: Path) -> None:
    rec = _import(root)
    dependent = next(i for i in rec["items"] if i["title"] == "local cleanup")
    covering = next(i for i in rec["items"] if i["title"] == "AFS-A-01 first package")
    covering["covers"] = ["AFS-A-09"]
    dependent["after"] = [covering["id"]]
    (root / "plan.md").write_text("# plan\nSpecification: docs/spec.md\n\n- [x] local cleanup\n", encoding="utf-8")
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    assert dependent["after"] == [] and not dependent.get("unmet_after")  # no id the record lacks is ever kept
    assert goal.check_deps(rec["items"]) is None
    assert all(set(i["after"]) <= {x["id"] for x in rec["items"]} for i in rec["items"])
    assert rc.reconcile(rec, _probes()).outcome != "escalate"


def _drifted_export(root: Path) -> tuple[dict, Path]:
    rec = _import(root)
    out = root / "exported.md"
    goal.export_plan(rec, out, root)
    _spec_v(root, SPEC.replace("third is accepted.", "third is accepted and audited."))
    return rec, out


def test_spec_sync_wins_over_an_older_revision_line_in_the_exported_plan(root: Path) -> None:
    rec, out = _drifted_export(root)
    back = goal.import_plan("g", out, "s1", root, NOW)
    assert back["spec_drift"]["why"] == "revision"  # export, change spec, import -> drift
    rc._merge_plan(rec, back)
    assert goal.check_spec_drift(rec, root)["why"] == "revision"
    goal.sync_spec(rec, root, NOW)
    assert "spec_drift" not in rec
    rec["source_plan"] = str(out)
    rc._merge_plan(rec, goal.import_plan("g", out, "s1", root, NOW, rc._plan_keys(rec)))  # old revision line again
    assert goal.check_spec_drift(rec, root) is None
    rc._refresh(root, rec, "s1", NOW)  # the non-pointer path: same order, same result
    assert "spec_drift" not in rec
    for item in rec["items"]:
        item["state"] = "done"
    _finish_spec(rec)
    assert rc.reconcile(rec, _probes()).outcome == "close"


def test_non_pointer_refresh_reports_and_clears_a_stale_revision_line(root: Path) -> None:
    rec, out = _drifted_export(root)
    rec["source_plan"] = str(out)
    rc._refresh(root, rec, "s1", NOW)
    assert rec["spec_drift"]["why"] == "revision"
    goal.sync_spec(rec, root, NOW)
    rc._refresh(root, rec, "s1", NOW)
    assert "spec_drift" not in rec


STEPS = "\n- [x] local cleanup\n- [x] more cleanup\n"
OTHER = "# Other\n\n#### OTH-01 Other task\n- **Acceptance:** other is accepted.\n"


def _plan_text(spec: str, revision: str | None) -> str:
    head = f"Specification: {spec}\n" if spec else ""
    return "# plan\n" + head + (f"Specification-Revision: {revision}\n" if revision is not None else "") + STEPS


def _record_with(root: Path, pinned: str) -> dict:
    """A record whose pin is {none, same path, other path}; its plan steps are all done."""
    (root / "docs" / "other.md").write_text(OTHER, encoding="utf-8")
    spec = {"none": "", "same": "docs/spec.md", "other": "docs/other.md"}[pinned]
    (root / "plan.md").write_text(_plan_text(spec, None), encoding="utf-8")
    rec = _import(root)
    assert bool(goal.spec_pins(rec)) == bool(spec)
    return rec


def _closable(rec: dict) -> bool:
    """What ``_judge`` closes on: reconcile says close, or verify-goal with nothing to verify and no drift."""
    decision = rc.reconcile(rec, _probes())
    return decision.outcome == "close" or (
        decision.outcome == "verify-goal" and not rec.get("spec_drift") and not rec["acceptance"]
    )


def _unlink_spec(root: Path) -> None:
    (root / "docs" / "spec.md").unlink()


REVISIONS = {
    "no-revision": lambda root: None,
    "equal": lambda root: goal.pin_spec("docs/spec.md", root)["blob"],
    "differing": lambda root: "0" * 40,
    "missing-file": lambda root: _unlink_spec(root),
    "missing-file-with-revision": lambda root: _unlink_spec(root) or "1" * 40,
}


@pytest.mark.parametrize("pinned", ["none", "same", "other"])
@pytest.mark.parametrize("variant", list(REVISIONS))
def test_a_plan_naming_a_specification_never_closes_on_checkboxes_alone(root: Path, pinned: str, variant: str) -> None:
    rec = _record_with(root, pinned)
    revision = REVISIONS[variant](root)
    (root / "plan.md").write_text(_plan_text("docs/spec.md", revision), encoding="utf-8")
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    goal.check_spec_drift(rec, root)
    assert goal.spec_pins(rec), "the record ends with a pin"
    crit = {c["id"] for c in rec["acceptance"]}
    full = "AFS-A-01" in {i["id"] for i in rec["items"]} and "AFS-A-01:acc" in crit
    assert full or rec.get("spec_drift"), "full scope, or a drift that blocks closing"
    assert not _closable(rec)


@pytest.mark.parametrize("variant", ["differing", "missing-file"])
@pytest.mark.parametrize("path", ["refresh", "pointer"])
def test_unpinned_record_reimported_with_a_named_specification_is_blocked(
    root: Path, tmp_path: Path, monkeypatch, variant: str, path: str
) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(tmp_path / "goals"))
    rec = _record_with(root, "none")
    revision = REVISIONS[variant](root)
    plan = root / "plan.md"
    plan.write_text(_plan_text("docs/spec.md", revision), encoding="utf-8")
    rec["source_plan"] = str(plan.resolve())
    if path == "refresh":
        rc._refresh(root, rec, "s1", NOW)
    else:
        goal.save(goal.goals_dir(cwd=root), rec)
        _, rec = rc._plan_record(root, plan, "s1", NOW)
    assert goal.spec_pins(rec) and rec["spec_drift"]["why"] == "revision"
    assert not _closable(rec)
    if variant == "differing":
        assert {"AFS-A-01", "AFS-A-03"} <= {i["id"] for i in rec["items"]}  # the scope is adopted as well


def test_a_conflicting_task_id_in_two_specifications_is_refused_with_a_clear_error(root: Path) -> None:
    rec = _import(root)
    (root / "docs" / "other.md").write_text(SPEC.replace("First task", "Clashing task"), encoding="utf-8")
    with pytest.raises(goal.GoalError, match="already belongs to another specification"):
        goal.sync_spec(rec, root, NOW, adopt="docs/other.md")
    assert [p["path"] for p in goal.spec_pins(rec)] == ["docs/spec.md"]  # nothing was changed
    plan = PLAN.replace("docs/spec.md\n", "docs/spec.md\nSpecification: docs/other.md\n")
    (root / "plan.md").write_text(plan, encoding="utf-8")
    fresh = _import(root)
    assert fresh["spec_drift"]["why"] == "path" and not _closable(fresh)


def test_spec_sync_with_a_missing_specification_is_a_goal_error(root: Path) -> None:
    rec = _import(root)
    with pytest.raises(goal.GoalError, match="unreadable"):
        goal.sync_spec(rec, root, NOW, adopt="docs/nope.md")


def test_drift_refusal_names_spec_sync_not_a_criterion(root: Path, tmp_path: Path) -> None:
    rec = _import(root)
    _finish_spec(rec)
    for item in rec["items"]:
        item["state"] = "done"
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n")
    goal.check_spec_drift(rec, root)
    text, closed = rc._judge(rec, tmp_path, NOW, False)
    assert not closed and text and "spec-sync" in text and "acceptance criteria are still open" not in text


def test_fresh_import_keeps_an_exported_dependency_on_a_task_the_spec_lacks(root: Path) -> None:
    rec = _import(root)
    out = root / "exported.md"
    work = next(i for i in rec["items"] if i["title"] == "local cleanup")
    work["unmet_after"] = ["AFS-A-09"]
    goal.export_plan(rec, out, root)
    back = goal.import_plan("g", out, "s1", root, NOW)
    item = next(i for i in back["items"] if i["title"] == "local cleanup")
    assert item["unmet_after"] == ["AFS-A-09"] and back["spec_drift"]["why"] == "dependency"


# --- the recovery command of a refusal is executed, not just read ----------------------------------------------------


def _drift_revision(root: Path) -> dict:
    rec = _import(root)
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n")
    return rec


def _drift_missing(root: Path) -> dict:
    rec = _import(root)
    _unlink_spec(root)
    return rec


DEP_LINE = "<!-- igx-after: AFS-A-09 -->"


def _drift_dependency(root: Path) -> dict:
    """The state a real plan produces: a step names an ``igx-after`` dependency nothing resolves."""
    (root / "plan.md").write_text(PLAN.replace("- [x] local cleanup\n", f"- [x] local cleanup\n{DEP_LINE}\n"))
    return _import(root)


def _drift_conflict(root: Path) -> dict:
    (root / "docs" / "other.md").write_text(SPEC.replace("First task", "Clashing task"), encoding="utf-8")
    (root / "plan.md").write_text(PLAN.replace("docs/spec.md\n", "docs/spec.md\nSpecification: docs/other.md\n"))
    return _import(root)


def _human_fix(root: Path, kind: str) -> None:
    if kind == "missing":
        _spec_v(root, SPEC)
    if kind == "path":  # what the refusal asks for: the clash is fixed in the specification files
        (root / "docs" / "other.md").write_text(OTHER, encoding="utf-8")
    if kind == "dependency":  # what the refusal asks for: the name is fixed in the plan file itself
        (root / "plan.md").write_text(PLAN, encoding="utf-8")


@pytest.mark.parametrize(
    ("kind", "build", "words"),
    [
        ("revision", _drift_revision, "changed since"),
        ("missing", _drift_missing, "is missing"),
        ("dependency", _drift_dependency, "AFS-A-09"),
        ("path", _drift_conflict, "specification files"),
    ],
)
def test_the_commands_in_a_drift_refusal_run_and_clear_the_drift(
    root: Path, tmp_path: Path, monkeypatch, capsys, kind: str, build, words: str
) -> None:
    monkeypatch.setenv("IGX_GOAL_DIR", str(tmp_path / "goals"))
    rec = build(root)
    _finish_spec(rec)
    for item in rec["items"]:
        item["state"] = "done"
    goal.check_spec_drift(rec, root)
    assert rec["spec_drift"]["why"] == ("revision" if kind == "missing" else kind)  # "path": the plan names a clash
    gdir = goal.goals_dir()
    assert goal.create(gdir, rec)
    text, closed = rc._judge(rec, gdir, NOW, False)
    assert text and not closed and words in text
    commands = [shlex.split(c)[3:] for c in re.findall(r"`([^`]+)`", text) if c.startswith("python -m scripts.hooks")]
    if kind == "revision":  # the one command: accept the changed revision
        assert commands and all("--session" in c and "--epoch" in c for c in commands)
    else:  # every other case is a fix in a file; the next Stop re-derives the state
        assert not commands and "--after" not in text and "--spec" not in text
    if kind == "dependency":
        assert str(root / "plan.md") in text and "AFS-A-09" in text
    _human_fix(root, kind)
    for argv in commands:  # the text names every command it wants run: each succeeds verbatim for the owning session
        assert goal.main([*argv, "--root", str(root)]) == goal.OK, (kind, argv, capsys.readouterr().err)
    after = goal.load(gdir, "g")
    for cycle in range(3):  # then two further Stop cycles over an unchanged plan file: the recovery holds
        if cycle or kind != "revision":  # a file fix takes effect at the next Stop
            rc._refresh(root, after, "s1", NOW)
        assert "spec_drift" not in after, (kind, cycle, after.get("spec_drift"))
        assert rc.reconcile(after, _probes()).derive != ["spec-sync"]


def test_a_cli_edge_to_an_unknown_item_is_refused_and_a_known_one_is_kept(
    root: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    gdir = tmp_path / "goals"
    monkeypatch.setenv("IGX_GOAL_DIR", str(gdir))
    args = ["--root", str(root), "--session", "s1", "--epoch", "1"]
    assert goal.main(["open", "g1", "--session", "s1", "--spec", "docs/spec.md", "--root", str(root)]) == goal.OK
    assert goal.main(["item", "g1", "--id", "AFS-A-03", "--after", "AFS-A-09", *args]) != goal.OK
    assert "unknown dependency AFS-A-09" in capsys.readouterr().err
    assert "AFS-A-09" not in goal.load(gdir, "g1")["items"][2]["after"]
    assert goal.main(["item", "g1", "--id", "AFS-A-03", "--after", "AFS-A-01", *args]) == goal.OK
    assert goal.load(gdir, "g1")["items"][2]["after"] == ["AFS-A-01"]


def test_a_second_specification_in_the_plan_is_adopted_and_a_removed_one_is_unpinned(root: Path) -> None:
    (root / "docs" / "other.md").write_text(OTHER, encoding="utf-8")
    rec = _import(root)
    (root / "plan.md").write_text(PLAN.replace("docs/spec.md\n", "docs/spec.md\nSpecification: docs/other.md\n"))
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    assert [p["path"] for p in goal.spec_pins(rec)] == ["docs/spec.md", "docs/other.md"]
    assert "OTH-01" in {i["id"] for i in rec["items"]} and goal.check_spec_drift(rec, root) is None
    goal.mark_criterion(rec, "AFS-A-01:acc", met_sha="a" * 40, now=NOW)  # evidence on the first specification
    (root / "plan.md").write_text("# plan\nSpecification: docs/other.md\n\n- [x] local cleanup\n", encoding="utf-8")
    removed = rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    assert [p["path"] for p in goal.spec_pins(rec)] == ["docs/other.md"]
    ids = {i["id"] for i in rec["items"]}
    assert ids >= {"AFS-A-01", "OTH-01"} and not ids & {"AFS-A-02", "AFS-A-03"}  # evidenced work is kept, the rest goes
    assert any(r.startswith("AFS-A-01 kept") for r in removed)
    assert {c["id"] for c in rec["acceptance"]} == {"AFS-A-01:acc", "OTH-01:acc"}


def test_sync_spec_handles_every_pin_on_its_own(root: Path) -> None:
    (root / "docs" / "other.md").write_text(OTHER, encoding="utf-8")
    rec = _import(root)
    goal.sync_spec(rec, root, NOW, adopt="docs/other.md")
    (root / "docs" / "other.md").unlink()
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n")
    done = goal.sync_spec(rec, root, NOW)
    assert done["unreadable"] == ["docs/other.md"] and "AFS-A-04" in {i["id"] for i in rec["items"]}
    assert goal.sync_spec(rec, root, NOW, adopt="docs/spec.md")["unreadable"] == []  # one path touches only that path


def test_session_start_shows_the_drift_on_the_second_line(root: Path, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("IGX_GOAL_MODE", raising=False)
    monkeypatch.setenv("IGX_GOAL_DIR", str(tmp_path / "goals"))
    monkeypatch.setenv("IGX_TOKEN_HOOKS", "0")
    (root / ".git").mkdir()
    (root / ".tmp/session/autonomy").mkdir(parents=True)
    plan = root / "plan.md"
    (root / ".tmp/session/autonomy/active-plan").write_text(str(plan) + "\n", encoding="utf-8")
    owner = json.dumps({"owner": "s1"})  # only the owning session is shown a pointer plan
    (root / ".tmp/session/autonomy/stop-state.json").write_text(owner, encoding="utf-8")
    _, rec = rc._plan_record(root, plan, "s1", NOW)
    goal.save(goal.goals_dir(cwd=root), rec)
    _spec_v(root, SPEC + "\n#### AFS-A-04 Fourth\n- **Acceptance:** fourth.\n")
    out = rc.session_start({"cwd": str(root), "session_id": "s1", "source": "startup"})
    lines = out["hookSpecificOutput"]["additionalContext"].splitlines()
    assert lines[1].startswith("SPECIFICATION DRIFT (revision)") and "docs/spec.md" in lines[1]


def test_an_unresolved_name_under_a_specification_line_is_removed_by_removing_it_from_the_plan(root: Path) -> None:
    with_name = "# plan\nSpecification: docs/spec.md\n\n- [x] AFS-A-01 first package\n"
    with_name += "- [ ] AFS-A-02 Second task <!-- igx-spec -->\n<!-- igx-after: AFS-A-09 -->\n"
    (root / "plan.md").write_text(with_name, encoding="utf-8")
    rec = _import(root)
    second = next(i for i in rec["items"] if i["id"] == "AFS-A-02")
    assert second["unmet_after"] == ["AFS-A-09"] and rec["spec_drift"]["why"] == "dependency"
    (root / "plan.md").write_text(with_name.replace("<!-- igx-after: AFS-A-09 -->\n", ""), encoding="utf-8")
    for _ in range(2):
        rc._refresh(root, rec, "s1", NOW)
        assert not any(i.get("unmet_after") for i in rec["items"]) and "spec_drift" not in rec


def test_a_mistyped_specification_path_corrected_in_the_plan_clears_the_drift_without_a_command(root: Path) -> None:
    (root / "plan.md").write_text(PLAN.replace("docs/spec.md", "docs/specc.md"), encoding="utf-8")
    rec = _import(root)
    assert rec["spec_drift"]["why"] == "revision" and rec["spec_drift"]["current"] == "missing"
    assert "python -m scripts.hooks" not in rc._drift_reason(rec) and "plan" in rc._drift_reason(rec)
    (root / "plan.md").write_text(PLAN, encoding="utf-8")
    for _ in range(2):
        rc._refresh(root, rec, "s1", NOW)
        assert "spec_drift" not in rec
    assert [p["path"] for p in goal.spec_pins(rec)] == ["docs/spec.md"]
    assert not any(i.get("spec") == "docs/specc.md" for i in rec["items"]) and "AFS-A-01" in {
        i["id"] for i in rec["items"]
    }


def test_removing_the_unresolved_name_from_the_plan_stays_removed(root: Path) -> None:
    rec = _drift_dependency(root)
    assert rec["spec_drift"]["why"] == "dependency"
    rc._refresh(root, rec, "s1", NOW)
    assert rec["spec_drift"]["why"] == "dependency"  # the unchanged plan keeps naming it
    (root / "plan.md").write_text(PLAN, encoding="utf-8")
    for _ in range(2):
        rc._refresh(root, rec, "s1", NOW)
        assert "spec_drift" not in rec and not any(i.get("unmet_after") for i in rec["items"])


def test_a_specification_item_is_finished_by_the_cli_not_by_a_checkbox(root: Path) -> None:
    rec = _import(root)
    rec["lease"] |= {"owner": "s1", "epoch": 3}
    for item in rec["items"]:
        item["state"] = "done" if not item.get("spec_task") else "ready"
    ready = [i["id"] for i in rec["items"] if i.get("spec_task")]
    text = rc._block_reason(rec, rc.Decision("continue", items=ready[:1]))
    assert "--state done" in text and "--session s1 --epoch 3" in text and "criterion" in text and ready[0] in text


def test_a_specification_named_late_in_the_plan_is_read(root: Path) -> None:
    lines = [*(["filler"] * 40), "Specification: docs/spec.md"]
    assert goal.plan_specs(lines) == [("docs/spec.md", "")]
    (root / "plan.md").write_text(
        "# plan\n" + "\n" * 30 + "Specification: docs/spec.md\n\n- [ ] one\n", encoding="utf-8"
    )
    assert {i["id"] for i in _import(root)["items"]} >= {"AFS-A-01", "AFS-A-02", "AFS-A-03"}


def test_a_pipe_in_a_step_title_survives_a_round_trip(root: Path, tmp_path: Path) -> None:
    (root / "plan.md").write_text("# plan\n\n- [ ] build a | b\n- [ ] ship it\n", encoding="utf-8")
    rec = _import(root)
    ids = {i["title"]: i["id"] for i in rec["items"]}
    goal.set_item(rec, ids["ship it"], after=[ids["build a | b"]])
    out = tmp_path / "out.md"
    goal.export_plan(rec, out, root)
    back = goal.import_plan("g", out, "s1", root, NOW)
    got = {i["title"]: i for i in back["items"]}
    assert got["ship it"]["after"] == [got["build a | b"]["id"]] and not got["ship it"].get("unmet_after")


def test_a_conflicting_import_keeps_no_pin_for_the_clashing_specification(root: Path) -> None:
    pinned = _import(root)  # a record whose plan named only the first specification
    rec = _drift_conflict(root)
    assert [p["path"] for p in goal.spec_pins(rec)] == ["docs/spec.md"] and rec["spec_drift"]["why"] == "path"
    rc._merge_plan(pinned, _import(root, known=rc._plan_keys(pinned)))
    assert goal.check_spec_drift(pinned, root)["why"] == "path" and not _closable(pinned)  # derived, not stored
    assert [p["path"] for p in goal.spec_pins(pinned)] == ["docs/spec.md"]


# --- export / import never loses a dependency (invariant I2) ----------------------------------------------------------

KINDS = {"step": "step-a-id", "titled": "build", "capital": "Ship-It", "spec": "AFS-A-02"}
GRAPH_PLAN = "# plan\nSpecification: docs/spec.md\n\n- [ ] step a\n"
SPEC_OWN = {"AFS-A-01": [], "AFS-A-02": ["AFS-A-01"], "AFS-A-03": ["AFS-A-01", "AFS-A-02"]}


def _graph_record(root: Path, order: tuple[str, ...]) -> tuple[dict, dict[str, str]]:
    (root / "plan.md").write_text(GRAPH_PLAN, encoding="utf-8")
    rec = _import(root)
    ids = {"step": next(i["id"] for i in rec["items"] if i.get("plan_key") == "step a")}
    goal.set_item(rec, "build", title="Build the thing")
    goal.set_item(rec, "Ship-It")
    ids |= {"titled": "build", "capital": "Ship-It", "spec": "AFS-A-02"}
    for n, kind in enumerate(order):  # every item waits on every earlier one of the permutation: all kinds meet
        item = next(i for i in rec["items"] if i["id"] == ids[kind])
        for earlier in order[:n]:
            item["after"].append(ids[earlier])
        assert goal.check_deps(rec["items"]) is None
    return rec, ids


def _graph(rec: dict) -> dict[str, list[str]]:
    return {i["id"]: sorted(i.get("after", [])) for i in rec["items"]}


@pytest.mark.parametrize("order", list(itertools.permutations(KINDS)))
def test_export_import_keeps_the_dependency_graph(root: Path, order: tuple[str, ...]) -> None:
    rec, _ = _graph_record(root, order)
    out = root / "exported.md"
    goal.export_plan(rec, out, root)
    fresh = goal.import_plan("g", out, "s1", root, NOW)
    assert _graph(fresh) == _graph(rec) and not any(i.get("unmet_after") for i in fresh["items"])
    into = copy.deepcopy(rec)  # export, then re-import into the existing record: the same graph, no duplicates
    rc._merge_plan(into, goal.import_plan("g", out, "s1", root, NOW, rc._plan_keys(into)))
    assert _graph(into) == _graph(rec)
    bare = copy.deepcopy(rec)  # ... and into a record that lost its edges: the plan restores every one
    for item in bare["items"]:
        item["after"] = list(SPEC_OWN.get(item["id"], []))
    rc._merge_plan(bare, goal.import_plan("g", out, "s1", root, NOW, rc._plan_keys(bare)))
    assert _graph(bare) == _graph(rec)


def test_titled_cli_item_keeps_its_dependent_waiting_after_a_round_trip(root: Path) -> None:
    rec = _import(root)
    goal.set_item(rec, "build", title="Build the thing")
    goal.set_item(rec, "ship", after=["build"])
    out = root / "exported.md"
    goal.export_plan(rec, out, root)
    back = goal.import_plan("g", out, "s1", root, NOW)
    ship = next(i for i in back["items"] if i["id"] == "ship")
    assert ship["after"] == ["build"] and rc.reconcile(back, _probes()).items != ["ship"]


def test_an_unresolvable_dependency_name_is_unmet_and_blocks_closing(root: Path) -> None:
    (root / "plan.md").write_text("# plan\n- [x] one\n  <!-- igx-after: no such step -->\n", encoding="utf-8")
    rec = _import(root)
    item = next(i for i in rec["items"] if i["title"] == "one")
    assert item["unmet_after"] == ["no such step"] and rec["spec_drift"]["why"] == "dependency"
    assert not _closable(rec)
    (root / "plan.md").write_text("# plan\n- [x] one\n", encoding="utf-8")  # the plan line is the only source: fix it
    rc._refresh(root, rec, "s1", NOW)
    assert not item.get("unmet_after") and "spec_drift" not in rec


def test_a_spec_dependency_added_by_the_cli_is_exported_and_survives(root: Path) -> None:
    rec = _import(root)
    goal.set_item(rec, "local-cli")
    goal.set_item(rec, "AFS-A-01", after=["local-cli"])
    out = root / "exported.md"
    goal.export_plan(rec, out, root)
    assert "AFS-A-01" in out.read_text(encoding="utf-8") and "id:local-cli" in out.read_text(encoding="utf-8")
    assert _graph(goal.import_plan("g", out, "s1", root, NOW)) == _graph(rec)


# --- K10: the dependency graph is synced against the previously pinned revision (no second store) -----------------


def _git_spec(root: Path) -> None:
    """Store the current specification text as a git object, as a committed pin has it."""
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(
        ["git", "hash-object", "-w", "--no-filters", "docs/spec.md"], cwd=root, check=True, capture_output=True
    )


def _revise(root: Path, rec: dict, text: str) -> dict:
    (root / "docs" / "spec.md").write_text(text, encoding="utf-8")
    return goal.sync_spec(rec, root, NOW)


def _items(rec: dict) -> dict:
    return {i["id"]: i for i in rec["items"]}


def test_k10_a_dependency_the_new_revision_drops_is_removed_and_a_new_one_added(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    assert _items(rec)["AFS-A-03"]["after"] == ["AFS-A-01", "AFS-A-02"]
    text = SPEC.replace("AFS-A-01, AFS-A-02 for rows they close", "AFS-A-02")
    text = text.replace("- **Depends:** AFS-A-01; soft: AFS-A-03", "- **Depends:** none; soft: AFS-A-03")
    out = _revise(root, rec, text)
    items = _items(rec)
    assert items["AFS-A-03"]["after"] == ["AFS-A-02"] and items["AFS-A-02"]["after"] == []
    assert sorted(out["removed"]) == ["AFS-A-02<-AFS-A-01", "AFS-A-03<-AFS-A-01"] and out["ambiguous"] == []
    _git_spec(root)
    out = _revise(root, rec, text.replace("- **Depends:** none; soft", "- **Depends:** AFS-A-01; soft"))
    assert _items(rec)["AFS-A-02"]["after"] == ["AFS-A-01"] and out["removed"] == []


def test_k10_progress_history_and_a_plan_authorized_dependency_are_kept(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    a3 = _items(rec)["AFS-A-03"]
    a3 |= {"state": "done", "attempts": 2, "pr": 7, "plan_after": ["AFS-A-01"]}
    out = _revise(root, rec, SPEC.replace("AFS-A-01, AFS-A-02 for rows they close", "AFS-A-02"))
    a3 = _items(rec)["AFS-A-03"]
    assert a3["after"] == ["AFS-A-01", "AFS-A-02"] and out["removed"] == []  # the plan stated it independently
    assert (a3["state"], a3["attempts"], a3["pr"]) == ("done", 2, 7)


def test_k10_removing_the_last_soft_dependency_clears_the_soft_order(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    assert _items(rec)["AFS-A-02"]["soft_after"] == ["AFS-A-03"]
    _revise(root, rec, SPEC.replace("AFS-A-01; soft: AFS-A-03", "AFS-A-01"))
    assert "soft_after" not in _items(rec)["AFS-A-02"]


def test_k10_cross_goal_dependencies_are_added_changed_and_removed(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    with_ext = SPEC.replace("- **Depends:** AFS-A-01; soft", "- **Depends:** AFS-A-01, other/OT-01; soft")
    _revise(root, rec, with_ext)
    assert _items(rec)["AFS-A-02"]["ext_after"] == ["other/OT-01"]
    _git_spec(root)
    _items(rec)["AFS-A-02"]["ext_open"] = ["other/OT-01"]
    out = _revise(root, rec, with_ext.replace("other/OT-01", "other/OT-02"))
    a2 = _items(rec)["AFS-A-02"]
    assert a2["ext_after"] == ["other/OT-02"] and "ext_open" not in a2 and out["removed"] == ["AFS-A-02<-other/OT-01"]
    _git_spec(root)
    _revise(root, rec, SPEC)
    assert "ext_after" not in _items(rec)["AFS-A-02"]


def test_k10_dropping_an_unresolvable_dependency_restores_executability(root: Path) -> None:
    broken = SPEC.replace("AFS-A-01, AFS-A-02 for rows they close", "AFS-A-01, AFS-A-09")
    (root / "docs" / "spec.md").write_text(broken, encoding="utf-8")
    _git_spec(root)
    rec = _import(root)
    assert goal.unmet(_items(rec)["AFS-A-03"]) == ["AFS-A-09"]
    _revise(root, rec, SPEC)
    assert goal.unmet(_items(rec)["AFS-A-03"]) == [] and _items(rec)["AFS-A-03"]["after"] == ["AFS-A-01", "AFS-A-02"]


def test_k10_a_real_cycle_is_still_detected_and_a_reversed_edge_is_none(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    out = _revise(root, rec, SPEC.replace("- **Depends:** none (X before AFS-A-03)", "- **Depends:** AFS-A-03"))
    assert _items(rec)["AFS-A-01"]["spec_unmet"] == ["cycle:AFS-A-03"] and out["removed"] == []
    (root / "docs" / "spec.md").write_text(SPEC, encoding="utf-8")
    _git_spec(root)
    rec = _import(root)
    reversed_ = SPEC.replace("- **Depends:** none (X before AFS-A-03)", "- **Depends:** AFS-A-02")
    reversed_ = reversed_.replace("- **Depends:** AFS-A-01; soft", "- **Depends:** none; soft")
    _revise(root, rec, reversed_)
    items = _items(rec)
    assert items["AFS-A-01"]["after"] == ["AFS-A-02"] and "spec_unmet" not in items["AFS-A-01"]
    assert goal.check_deps(rec["items"]) is None


def test_k10_the_sync_is_idempotent(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    text = SPEC.replace("AFS-A-01, AFS-A-02 for rows they close", "AFS-A-02")
    _revise(root, rec, text)
    snapshot = copy.deepcopy(rec)
    out = goal.sync_spec(rec, root, NOW)
    assert out["removed"] == [] and out["ambiguous"] == [] and rec == snapshot


def test_k10_an_edge_of_unknown_origin_is_reported_never_removed(root: Path) -> None:
    rec = _import(root)  # no git object for the pinned revision: the previous graph cannot be read
    out = _revise(root, rec, SPEC.replace("AFS-A-01, AFS-A-02 for rows they close", "AFS-A-02"))
    assert _items(rec)["AFS-A-03"]["after"] == ["AFS-A-01", "AFS-A-02"] and out["ambiguous"] == ["AFS-A-03<-AFS-A-01"]


def test_k10_an_edge_of_unknown_origin_is_reported_on_an_unchanged_revision_too(root: Path) -> None:
    _git_spec(root)
    rec = _import(root)
    _items(rec)["AFS-A-02"]["after"].append("AFS-A-03")  # stated by no revision and no plan
    _items(rec)["AFS-A-03"]["after"].remove("AFS-A-02")
    out = goal.sync_spec(rec, root, NOW)
    assert out["ambiguous"] == ["AFS-A-02<-AFS-A-03"] and "AFS-A-03" in _items(rec)["AFS-A-02"]["after"]
