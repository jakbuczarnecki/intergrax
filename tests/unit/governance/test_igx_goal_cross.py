# © Artur Czarnecki. All rights reserved.
"""Cross-goal dependencies: ``<goal>/<TASK-ID>`` in a Depends field, enforced against the other goal's record."""

from __future__ import annotations

from pathlib import Path

from scripts.hooks import igx_goal as goal
from scripts.hooks import igx_reconcile as rc

NOW = 100000.0
REPO = Path(__file__).resolve().parents[3]
SPECS = REPO / "docs/project/maintainers/delivery-specifications"


def _rec(goal_id: str, *items: dict) -> dict:
    rec = goal.new_record(goal_id, "order\nsecond", "s", [], NOW)
    for item in items:
        goal.set_item(rec, **item)
    rec["acceptance"] = []
    return rec


def _with_ext(rec: dict, item_id: str, *refs: str) -> dict:
    next(i for i in rec["items"] if i["id"] == item_id)["ext_after"] = list(refs)
    return rec


def _lookup(*records: dict):
    table = {(r["id"], i["id"]): i for r in records for i in r["items"]}
    return lambda g, t: table.get((g, t))


def _probes(*others: dict) -> rc.Probes:
    return rc.Probes(now=NOW, goal_item=_lookup(*others))


def test_grammar_reads_goal_task_tokens_and_ignores_the_rest() -> None:
    got = goal._dep_ids("AFS-A-01, arch-freeze/AFS-W4-04 (note: other/AFS-W9-09); soft: late/AFS-W1-01", {"AFS"})
    assert got["ext"] == ["arch-freeze/AFS-W4-04"]  # a qualifier and a soft token name nothing
    assert got["after"] == ["AFS-A-01"] and not got["bad"] and not got["soft"]
    assert goal._dep_ids("docs/x/AFS-A-01", {"AFS"})["ext"] == []  # a path is not a goal reference
    only = goal._dep_ids("arch-freeze/AFS-W4-04", {"ECS"})
    assert only["ext"] == ["arch-freeze/AFS-W4-04"] and not only["bad"] and not only["after"]


def test_spec_graph_keeps_the_reference_on_the_item_and_reports_a_self_reference() -> None:
    text = "#### ECS-A-01 One\n- **Depends:** other/AFS-W1-01\n- **Acceptance:** a.\n\n"
    text += "#### ECS-A-02 Two\n- **Depends:** g/ECS-A-01\n- **Acceptance:** b.\n"
    rec = _rec("g", {"item_id": "ECS-A-01"}, {"item_id": "ECS-A-02"})
    for i in rec["items"]:
        i["spec"], i["spec_task"] = "docs/s.md", i["id"]
    goal.apply_spec_graph(rec, "docs/s.md", goal.spec_tasks(text))
    one, two = rec["items"]
    assert one["ext_after"] == ["other/AFS-W1-01"] and "spec_unmet" not in one
    assert "ext_after" not in two and two["spec_unmet"] == ["ext-self:g/ECS-A-01"] and goal.unmet(two)


def test_open_task_of_another_goal_blocks_the_item_and_the_goal_waits() -> None:
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04"})
    rec = _with_ext(_rec("g", {"item_id": "S7-01"}), "S7-01", "arch-freeze/AFS-W4-04")
    d = rc.reconcile(rec, _probes(other))
    assert rec["items"][0]["ext_open"] == ["arch-freeze/AFS-W4-04"] and not goal.unmet(rec["items"][0])
    assert (d.outcome, d.items, d.waits) == ("wait", [], ["goal:arch-freeze/AFS-W4-04"])
    assert d.schedule["dep_blocked"] == ["S7-01"] and not rc._startable(rec) and "S7-01" not in rc.digest(rec)[1:]


def test_done_task_of_another_goal_releases_the_item(tmp_path: Path) -> None:
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04", "state": "done"})
    rec = _with_ext(_rec("g", {"item_id": "S7-01"}), "S7-01", "arch-freeze/AFS-W4-04")
    d = rc.reconcile(rec, _probes(other))
    assert (d.outcome, d.items) == ("continue", ["S7-01"]) and "ext_open" not in rec["items"][0]
    goal.save(tmp_path, other)
    assert [i["id"] for i in rc._startable(rec, None, NOW, tmp_path)] == ["S7-01"]


def test_the_reference_is_read_afresh_so_a_reopened_task_blocks_again() -> None:
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04", "state": "done"})
    rec = _with_ext(_rec("g", {"item_id": "S7-01"}), "S7-01", "arch-freeze/AFS-W4-04")
    rc.reconcile(rec, _probes(other))
    other["items"][0]["state"] = "ready"
    assert rc.reconcile(rec, _probes(other)).outcome == "wait" and rec["items"][0]["ext_open"]


def test_unknown_goal_or_task_fails_closed_and_is_reported() -> None:
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04", "state": "done"})
    for ref in ("nowhere/AFS-W4-04", "arch-freeze/AFS-W9-99"):
        rec = _with_ext(_rec("g", {"item_id": "S7-01"}), "S7-01", ref)
        d = rc.reconcile(rec, _probes(other))
        assert rec["items"][0]["ext_unmet"] == [f"ext-unknown:{ref}"] and "ext_open" not in rec["items"][0]
        assert d.outcome == "escalate" and d.escalation == "contradiction" and f"ext-unknown:{ref}" in d.reason
        assert d.items == []


def test_a_cycle_across_goals_is_reported_never_followed() -> None:
    a = _with_ext(_rec("a", {"item_id": "A-1"}), "A-1", "b/B-1")
    b = _with_ext(_rec("b", {"item_id": "B-1"}), "B-1", "a/A-1")
    for rec, other in ((a, b), (b, a)):
        d = rc.reconcile(rec, _probes(other))
        assert d.outcome == "escalate" and d.escalation == "contradiction" and "ext-cycle" in d.reason
    # a longer cycle: a/A-2 waits on b/B-2, whose own-goal dependency B-3 waits on a/A-2's dependent A-3
    a = _with_ext(_rec("a", {"item_id": "A-2"}, {"item_id": "A-3", "after": ["A-2"]}), "A-2", "b/B-2")
    b = _with_ext(_rec("b", {"item_id": "B-3"}, {"item_id": "B-2", "after": ["B-3"]}), "B-3", "a/A-3")
    long = rc.reconcile(a, _probes(b))
    assert (long.outcome, long.escalation) == ("escalate", "contradiction")
    assert a["items"][0]["ext_unmet"] == ["ext-cycle:b/B-2"]


def test_an_acyclic_chain_across_three_goals_is_accepted() -> None:
    c = _rec("c", {"item_id": "C-1", "state": "done"})
    b = _with_ext(_rec("b", {"item_id": "B-1"}), "B-1", "c/C-1")
    a = _with_ext(_rec("a", {"item_id": "A-1"}), "A-1", "b/B-1")
    goal.resolve_external(a, _lookup(b, c))
    assert a["items"][0]["ext_open"] == ["b/B-1"] and "ext_unmet" not in a["items"][0]


def test_local_probes_read_the_other_record_read_only(tmp_path: Path) -> None:
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04", "state": "done"})
    goal.save(tmp_path, other)
    before = (tmp_path / "arch-freeze.json").read_bytes()
    probes = rc.local_probes(tmp_path, NOW)
    assert probes.goal_item("arch-freeze", "AFS-W4-04")["state"] == "done"
    assert probes.goal_item("arch-freeze", "nope") is None and probes.goal_item("missing", "X-1") is None
    assert probes.goal_item("../evil", "X-1") is None
    assert (tmp_path / "arch-freeze.json").read_bytes() == before


def test_delivery_specifications_name_the_arch_freeze_tasks_as_cross_goal_edges() -> None:
    text = (SPECS / "ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md").read_text("utf-8")
    ecs = {t["id"]: t for t in goal.spec_tasks(text)}
    assert ecs["ECS-S7-01"]["ext"] == ["arch-freeze/AFS-W4-04"]
    assert ecs["ECS-S7-04"]["ext"] == ["arch-freeze/AFS-W6-11"] and ecs["ECS-S7-05"]["ext"] == ["arch-freeze/AFS-W6-11"]
    assert not [t["id"] for t in ecs.values() if t["unreadable"]]
    iis = {
        t["id"]: t
        for t in goal.spec_tasks((SPECS / "INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md").read_text("utf-8"))
    }
    assert iis["IIS-W0-07"]["ext"] == ["arch-freeze/AFS-W8-06"]  # K4: formal ARCH-FREEZE closure is an enforced edge
    for name in ("ARCH_FREEZE", "INTERGRAX_INTELLIGENCE", "ADAPTIVE_HARNESS"):
        for t in goal.spec_tasks(next(SPECS.glob(f"{name}*SPECIFICATION.md")).read_text("utf-8")):
            assert t["ext"] in ([], iis["IIS-W0-07"]["ext"]) and not t["unreadable"], t["id"]


def test_k4_no_depends_qualifier_hides_an_external_input_the_engine_never_sees() -> None:
    """A parenthesised qualifier is dropped by the grammar; an external input lives in an edge, the Acceptance or an
    Operator wait, never only in a qualifier marked 'never scheduled here: <input>'."""
    for spec in SPECS.glob("*SPECIFICATION.md"):
        for line in spec.read_text("utf-8").splitlines():
            if line.startswith("- **Depends:**"):
                assert "never scheduled here:" not in line, line[:120]


def _executor_view() -> rc.HostView:
    kind = sorted(rc.EXECUTOR_TYPES)[0]
    agent = rc.HostAgent(id="ag1", type=kind, finished=False, refs=frozenset({"S7-01"}))
    return rc.HostView(observable=True, agents={"ag1": agent}, session="s")


def test_observe_reads_the_other_goal_live_before_any_reconcile(tmp_path: Path) -> None:
    """No reconcile ran: the saved record has ``ext_after`` but no (or a stale) ``ext_open``."""
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04"})
    goal.save(tmp_path, other)
    rec = _with_ext(_rec("g", {"item_id": "S7-01"}), "S7-01", "arch-freeze/AFS-W4-04")
    assert "ext_open" not in rec["items"][0]
    assert rc._startable(rec, None, NOW, tmp_path) == []
    assert rc.observe(rec, _executor_view(), NOW, tmp_path) == [] and rec["items"][0]["state"] == "ready"
    rec["items"][0]["ext_open"] = []  # a stale saved value is never trusted
    assert rc._startable(rec, None, NOW, tmp_path) == []
    assert rc._startable(rec, None, NOW) == []  # no goals dir: fail closed
    other["items"][0]["state"] = "done"
    goal.save(tmp_path, other)
    assert [i["id"] for i in rc._startable(rec, None, NOW, tmp_path)] == ["S7-01"]
    changes = rc.observe(rec, _executor_view(), NOW, tmp_path)
    assert [c["state"] for c in changes] == ["running"]


def test_a_reopened_task_stops_a_startable_item(tmp_path: Path) -> None:
    other = _rec("arch-freeze", {"item_id": "AFS-W4-04", "state": "done"})
    goal.save(tmp_path, other)
    rec = _with_ext(_rec("g", {"item_id": "S7-01"}), "S7-01", "arch-freeze/AFS-W4-04")
    assert [i["id"] for i in rc._startable(rec, None, NOW, tmp_path)] == ["S7-01"]
    other["items"][0]["state"] = "ready"
    goal.save(tmp_path, other)
    assert rc._startable(rec, None, NOW, tmp_path) == []


def test_any_goal_slash_task_token_is_a_reference_and_unknown_ones_fail_closed() -> None:
    got = goal._dep_ids("Foo/AFS-W4-04", {"AFS"})
    assert got["ext"] == ["Foo/AFS-W4-04"] and not got["after"]
    rec = _with_ext(_rec("g", {"item_id": "A-1"}), "A-1", "Foo/AFS-W4-04")
    d = rc.reconcile(rec, _probes())
    assert rec["items"][0]["ext_unmet"] == ["ext-unknown:Foo/AFS-W4-04"] and d.escalation == "contradiction"


def test_a_done_item_keeps_no_derived_external_state() -> None:
    rec = _with_ext(_rec("g", {"item_id": "A-1", "state": "done"}), "A-1", "gone/X-1")
    rec["items"][0]["ext_unmet"] = ["ext-unknown:gone/X-1"]
    goal.resolve_external(rec, _lookup())
    assert "ext_unmet" not in rec["items"][0] and not goal.unmet(rec["items"][0])


def test_each_other_record_is_read_once_per_probe_set(tmp_path: Path, monkeypatch) -> None:
    goal.save(tmp_path, _rec("arch-freeze", {"item_id": "A-1"}, {"item_id": "A-2"}))
    reads: list[str] = []
    real = goal.load
    monkeypatch.setattr(goal, "load", lambda d, g: (reads.append(g), real(d, g))[1])
    probes = rc.local_probes(tmp_path, NOW)
    assert probes.goal_item("arch-freeze", "A-1") and probes.goal_item("arch-freeze", "A-2")
    assert probes.goal_item("arch-freeze", "A-9") is None and reads == ["arch-freeze"]
