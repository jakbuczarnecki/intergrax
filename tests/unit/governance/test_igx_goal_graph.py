# © Artur Czarnecki. All rights reserved.
"""Dependency graph of a pinned specification (R6) and explicit wait kinds (R7): grammar, migration, dispatch."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 100000.0
SPEC = """# Spec

#### ZZ-A1-01 First of A1
- **Depends:** none.
- **Acceptance:** a1-01.

#### ZZ-A1-02 Second of A1
- **Depends:** ZZ-A1-01.
- **Acceptance:** a1-02.

#### ZZ-A1-03 Withdrawn – WITHDRAWN
- **Status:** WITHDRAWN (decision).

#### ZZ-B-01 Side task
- **Depends:** none; complete before ZZ-G-01.
- **Acceptance:** b-01.

#### ZZ-B-02 Side task with own work
- **Depends:** ZZ-B-01; OD-9 decision recorded (part of this task).
- **Acceptance:** b-02.

#### ZZ-G-01 Gate
- **Depends:** A1, ZZ-B-02 (row 3); soft: ZZ-C-01.
- **Acceptance:** gate.

#### ZZ-C-01 After the stage
- **Depends:** G complete.
- **Acceptance:** c-01.
"""
PLAN = "# plan\nSpecification: docs/spec.md\n\n- [ ] local step\n"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "spec.md").write_text(SPEC, encoding="utf-8")
    (tmp_path / "plan.md").write_text(PLAN, encoding="utf-8")
    return tmp_path


def _import(root: Path) -> dict:
    return goal.import_plan("g", root / "plan.md", "s1", root, NOW)


def _items(rec: dict) -> dict[str, dict]:
    return {i["id"]: i for i in rec["items"]}


def test_stage_tokens_before_soft_and_own_work_are_read() -> None:
    tasks = {t["id"]: t for t in goal.spec_tasks(SPEC)}
    assert tasks["ZZ-G-01"]["after"] == ["ZZ-A1-01", "ZZ-A1-02", "ZZ-B-02", "ZZ-B-01"]  # A1 = its active tasks; before
    assert tasks["ZZ-G-01"]["soft"] == ["ZZ-C-01"]  # soft: ordering only, never in ``after``
    assert tasks["ZZ-C-01"]["after"] == ["ZZ-G-01"]  # ``G complete``: the stage token with its qualifier
    assert tasks["ZZ-B-02"]["after"] == ["ZZ-B-01"]  # ``part of this task`` names no dependency
    assert not any(t["unreadable"] for t in tasks.values())


@pytest.mark.parametrize(
    ("depends", "unreadable"),
    [
        ("ZZ-A1-07", ["ZZ-A1-07"]),  # unknown id of the family
        ("ZZ-A1-03", ["ZZ-A1-03"]),  # withdrawn
        ("Q9", ["Q9"]),  # unknown stage token
        ("draft revision of the record", ["draft revision of the record"]),  # prose the grammar cannot read
        ("OD-1 decision", ["OD-1 decision"]),  # another family only
        ("ZZ-A1-01..ZZ-B-02", ["ZZ-A1-01..ZZ-B-02"]),  # a range across prefixes
        ("none; before Q9", ["Q9"]),  # an unknown ``before`` target
    ],
)
def test_nothing_the_grammar_cannot_read_is_dropped(depends: str, unreadable: list[str]) -> None:
    text = SPEC + f"\n#### ZZ-D-01 Probe\n- **Depends:** {depends}\n- **Acceptance:** d.\n"
    task = next(t for t in goal.spec_tasks(text) if t["id"] == "ZZ-D-01")
    assert task["unreadable"] == unreadable


def test_import_builds_the_whole_graph_and_a_cycle_is_reported_not_dropped(root: Path) -> None:
    rec = _import(root)
    items = _items(rec)
    assert set(items["ZZ-G-01"]["after"]) == {"ZZ-A1-01", "ZZ-A1-02", "ZZ-B-01", "ZZ-B-02"}
    assert items["ZZ-G-01"]["soft_after"] == ["ZZ-C-01"] and "spec_drift" not in rec
    (root / "docs" / "spec.md").write_text(
        SPEC.replace("- **Depends:** ZZ-A1-01.", "- **Depends:** ZZ-A1-01; ZZ-C-01."), encoding="utf-8"
    )
    goal.sync_spec(rec, root, NOW)
    items = _items(rec)
    assert "ZZ-C-01" not in items["ZZ-A1-02"]["after"] and items["ZZ-A1-02"]["spec_unmet"] == ["cycle:ZZ-C-01"]
    assert rec["spec_drift"]["why"] == "dependency" and goal.check_deps(rec["items"]) is None


def test_a_record_from_the_older_parser_gains_its_edges_and_keeps_its_progress(root: Path) -> None:
    rec = _import(root)
    old = copy.deepcopy(rec)
    for item in old["items"]:  # what the old parser wrote: stage tokens and ``before`` silently dropped
        if item["id"] == "ZZ-G-01":
            item["after"] = ["ZZ-B-02"]
        if item["id"] == "ZZ-C-01":
            item["after"] = []
        if item["id"] == "ZZ-A1-01":
            item |= {"state": "done", "attempts": 2, "history": ["kept"], "producer": {"agent": "a1"}}
    old["waits"].append({"key": "task x", "kind": "task", "arg": "x", "state": "live"})
    goal.check_spec_drift(old, root)
    items = _items(old)
    assert set(items["ZZ-G-01"]["after"]) == {"ZZ-A1-01", "ZZ-A1-02", "ZZ-B-01", "ZZ-B-02"}
    assert items["ZZ-C-01"]["after"] == ["ZZ-G-01"]
    assert items["ZZ-A1-01"]["state"] == "done" and items["ZZ-A1-01"]["attempts"] == 2  # progress kept
    assert items["ZZ-A1-01"]["history"] == ["kept"] and items["ZZ-A1-01"]["producer"] == {"agent": "a1"}
    assert old["waits"][-1]["key"] == "task x" and old["acceptance"] == rec["acceptance"]
    once = copy.deepcopy(old)
    goal.check_spec_drift(old, root)
    assert old == once  # idempotent


def test_a_changed_revision_is_not_taken_over_by_the_migration(root: Path) -> None:
    rec = _import(root)
    (root / "docs" / "spec.md").write_text(SPEC.replace("- **Depends:** G complete.", "- **Depends:** A1."), "utf-8")
    goal.check_spec_drift(rec, root)
    assert _items(rec)["ZZ-C-01"]["after"] == ["ZZ-G-01"] and rec["spec_drift"]["why"] == "revision"


def test_an_unresolved_dependency_is_never_dispatched_and_escalates_as_a_contradiction(root: Path) -> None:
    (root / "docs" / "spec.md").write_text(SPEC.replace("- **Depends:** G complete.", "- **Depends:** Q9."), "utf-8")
    rec = _import(root)
    assert _items(rec)["ZZ-C-01"]["spec_unmet"] == ["Q9"]
    probes = rc.Probes(now=NOW, evidence_valid=lambda c: True)
    first = rc.reconcile(rec, probes)
    assert "ZZ-C-01" not in first.items and "ZZ-C-01" in first.schedule["dep_blocked"]
    for item in rec["items"]:
        if item["id"] != "ZZ-C-01":
            item["state"] = "done"
    last = rc.reconcile(rec, probes)
    assert last.outcome == "escalate" and last.escalation == "contradiction" and "ZZ-C-01<-Q9" in last.reason


@pytest.mark.parametrize(
    ("text", "ref"),
    [
        ("operator PR 1603", ""),  # a decision: only an exact "PR <n> @ <sha>" is probed
        ("PR 1603 merged", "pr:1603"),
        ("pr-merged #1540@ABCDEF1", "pr:1540@abcdef1"),
        ("checks " + "a" * 40, "sha:" + "a" * 40),
        ("decision table refresh", ""),
    ],
)
def test_a_wait_names_what_the_probes_verify(text: str, ref: str) -> None:
    assert goal.wait_ref(text) == ref


def test_a_plan_wait_read_as_operator_by_the_old_regex_is_migrated_to_its_explicit_kind(root: Path) -> None:
    (root / "plan.md").write_text(
        "# plan\n\n- [!] refresh - waiting: decision table refresh in PR 12\n", encoding="utf-8"
    )
    rec = _import(root)
    step = rec["items"][0]
    assert rec["waits"][0]["kind"] == "task" and step["wait"] == f"task {step['id']}"
    old = copy.deepcopy(rec)  # the record as the regex wrote it
    old["waits"] = [{"key": f"operator {step['id']}", "kind": "operator", "arg": step["id"], "state": "live"}]
    old["items"][0]["wait"] = f"operator {step['id']}"
    rc._merge_plan(old, copy.deepcopy(rec))  # noqa: SLF001 - the plan merge every Stop runs
    assert old["items"][0]["wait"] == f"task {step['id']}"
    assert [w["kind"] for w in old["waits"]] == ["task"]
