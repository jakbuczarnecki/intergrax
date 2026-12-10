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
        assert goal.sync_spec(rec, root, NOW) == {"reopened": ["AFS-A-02"]}, n
        item = next(i for i in rec["items"] if i["id"] == "AFS-A-02")
        assert item["state"] == "ready"  # open again after every accepted change
        item["state"] = "done"
    live = [c for c in rec["acceptance"] if c["id"].startswith("AFS-A-02:acc") and c["state"] != "superseded"]
    assert [c["check"]["value"] for c in live] == ["second is accepted, audited and signed."]
    assert len(goal.spec_pins(rec)) == 1 and "spec_drift" not in rec
    _spec_v(root, SPEC)  # back to the first text: a new criterion, never a duplicate id
    assert goal.sync_spec(rec, root, NOW) == {"reopened": ["AFS-A-02"]}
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
    assert work["after"] == ["AFS-A-04"] and "unmet_after" not in work and "spec_drift" not in rec


def test_removed_step_covering_an_unknown_task_leaves_the_dependent_marked_not_broken(root: Path) -> None:
    rec = _import(root)
    dependent = next(i for i in rec["items"] if i["title"] == "local cleanup")
    covering = next(i for i in rec["items"] if i["title"] == "AFS-A-01 first package")
    covering["covers"] = ["AFS-A-09"]
    dependent["after"] = [covering["id"]]
    (root / "plan.md").write_text("# plan\nSpecification: docs/spec.md\n\n- [x] local cleanup\n", encoding="utf-8")
    rc._merge_plan(rec, _import(root, known=rc._plan_keys(rec)))
    assert dependent["after"] == [] and dependent["unmet_after"] == ["AFS-A-09"]
    assert goal.check_deps(rec["items"]) is None
    assert goal.check_spec_drift(rec, root)["why"] == "dependency"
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
    full = pinned != "other" and "AFS-A-01" in {i["id"] for i in rec["items"]} and "AFS-A-01:acc" in crit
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
    assert fresh["spec_drift"]["why"] == "conflict" and not _closable(fresh)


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
