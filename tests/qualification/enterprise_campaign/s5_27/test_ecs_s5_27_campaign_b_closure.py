# ruff: noqa: E501
"""ECS-S5-27: Campaign B closure accounting (13 W2 items, 12 work areas, 51 findings).

The test loads the committed builder and the committed output. It fails on a missing, duplicated or
unverified row, and the seeded tests prove that the checker itself can fail.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
DIR = ROOT / "docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27"
_spec = importlib.util.spec_from_file_location("build_campaign_b_closure", DIR / "build_campaign_b_closure.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

BLOCKER_FIELDS = ("owner", "required_input", "revision", "unblock_route", "consuming_item")
GOOD_VERDICTS = {"PASS", "PASS_SCOPED", "PASS_WITH_CORRECTIONS", "CONFIRMED", "CONFIRMED_SCOPED"}


def load():
    return [
        json.loads(x) for x in (DIR / "CAMPAIGN_B_CLOSURE.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()
    ]


def accounting_errors(ids, expected):
    seen = set()
    dup = sorted({i for i in ids if i in seen or seen.add(i)})
    return {"missing": sorted(set(expected) - set(ids)), "duplicate": dup, "extra": sorted(set(ids) - set(expected))}


def row_errors(rows):
    """Return a list of defects: unverified, unowned or inconsistent rows."""
    errs = []
    for r in rows:
        if r["kind"] != "finding":
            continue
        fid = r["finding_id"]
        if r["state"] in ("CLOSED", "CLOSED_WITH_RESIDUAL_BLOCKERS"):
            if r["disposition"] not in B.DISPOSITIONS:
                errs.append(f"{fid}: closed without a section 1.8 disposition")
            if r["verdict"] not in GOOD_VERDICTS or not r["verdict_covers_disposition"]:
                errs.append(f"{fid}: closed without a covering independent verdict")
            if r["disposition"] == "OPERATOR_ACCEPTED_LIMITATION" and not r.get("accepted_limitation_decision"):
                errs.append(f"{fid}: accepted limitation without a D-2 decision")
        elif r["state"] == "EXACT_BLOCKER":
            if r["disposition"] is not None:
                errs.append(f"{fid}: exact blocker must not carry a disposition")
        elif r["state"] != "OPEN":
            errs.append(f"{fid}: unknown state {r['state']}")
        if r["state"] in ("EXACT_BLOCKER", "CLOSED_WITH_RESIDUAL_BLOCKERS") or r["blocker"]:
            b = r["blocker"] or {}
            for k in BLOCKER_FIELDS:
                if not b.get(k):
                    errs.append(f"{fid}: blocker field {k} empty")
        if not r["evidence"] or not r["revision"] or not r["verdict_file"]:
            errs.append(f"{fid}: evidence, revision or verdict file missing")
    return errs


def test_counts_and_sets():
    rows = load()
    routes = B.spec_routes()
    expected = [i for _, ids in routes.values() for i in ids]
    assert len(expected) == 51
    got = [r["finding_id"] for r in rows if r["kind"] == "finding"]
    assert accounting_errors(got, expected) == {"missing": [], "duplicate": [], "extra": []}
    w2 = [r["item"] for r in rows if r["kind"] == "w2_item"]
    assert accounting_errors(w2, B.W2_ITEMS) == {"missing": [], "duplicate": [], "extra": []}
    assert len(w2) == 13
    wb = [r["work_area"] for r in rows if r["kind"] == "work_area"]
    assert accounting_errors(wb, list(B.AREAS)) == {"missing": [], "duplicate": [], "extra": []}
    assert len(wb) == 12


def test_every_finding_is_in_the_master_matrix():
    ids = {r["finding_id"] for r in load() if r["kind"] == "finding"}
    assert ids <= B.matrix_ids()


def test_no_unverified_or_unowned_row():
    assert row_errors(load()) == []


def test_exactly_one_disposition_or_blocker_per_finding():
    for r in (x for x in load() if x["kind"] == "finding"):
        if r["state"] == "EXACT_BLOCKER":
            assert r["disposition"] is None and r["blocker"]
        elif r["state"] == "OPEN":
            assert r["verdict_covers_disposition"] is False
        else:
            assert r["disposition"] in B.DISPOSITIONS


def test_no_accepted_limitation_without_d2_record():
    rows = [r for r in load() if r["kind"] == "finding"]
    assert not [r for r in rows if r["disposition"] == "OPERATOR_ACCEPTED_LIMITATION"]
    a1_012 = next(r for r in rows if r["finding_id"] == "EQOA-A1-012")
    assert a1_012["state"] == "EXACT_BLOCKER" and a1_012["blocker"]["owner"] == "Operator"


def test_latest_verdict_used_and_history_visible_for_s5_24():
    rows = load()
    f = [r for r in rows if r["kind"] == "finding" and r["work_area"] == "WB10"]
    assert {r["latest_verdict_used"] for r in f} == {"INDEPENDENT_VERDICT_2.md"}
    area = next(r for r in rows if r["kind"] == "work_area" and r["work_area"] == "WB10")
    notes = " ".join(h["note"] for h in area["history"])
    assert "FAIL" in notes and "A2-030" in notes
    for r in (x for x in rows if x["kind"] == "work_area"):
        assert r["history"], f"{r['work_area']}: older verdicts must stay visible"


def test_a2_030_has_one_owner_and_one_consuming_item_per_part():
    r = next(x for x in load() if x["kind"] == "finding" and x["finding_id"] == "EQOA-A2-030")
    parts = {p["part"]: p for p in r["parts"]}
    assert set(parts) == {"a", "b", "c", "d"}
    assert parts["a"]["state"] == "CLOSED"
    for k in "bcd":
        assert parts[k]["state"] == "EXACT_BLOCKER"
        assert isinstance(parts[k]["owner"], str) and "," not in parts[k]["owner"] and " and " not in parts[k]["owner"]
        assert isinstance(parts[k]["consuming_item"], str) and parts[k]["consuming_item"].startswith("ECS-S")
        assert parts[k]["required_input"] and parts[k]["unblock_route"]
    assert "does not restore" in parts["b"]["unblock_route"]


def test_w2_state_follows_the_independent_verdict():
    w2 = {r["item"]: r for r in load() if r["kind"] == "w2_item"}
    verdicts = {
        v["id"]: v["verdict"]
        for v in (json.loads(x) for x in (ROOT / B.W2_VERDICTS).read_text(encoding="utf-8").splitlines() if x.strip())
    }
    for item, r in w2.items():
        assert r["result"] == verdicts[item] and r["independent_verdict"]
        assert r["state"] == ("CLOSED" if verdicts[item] == "MET" else "EXACT_BLOCKER")
        assert r["negative_test_evidence"] and r["independence_statement"] and r["revision"]
    assert w2["ECS-S5-07"]["producer_record_result"] == "NOT_MET"
    assert "#1692" in w2["ECS-S5-13"]["blocker"]["required_input"]


def test_every_row_is_closed_or_names_an_exact_blocker():
    for r in load():
        assert r["state"] in ("CLOSED", "CLOSED_WITH_RESIDUAL_BLOCKERS", "EXACT_BLOCKER"), r
        if r["state"] != "CLOSED":
            assert all(r["blocker"].get(k) for k in BLOCKER_FIELDS), r


def test_split_for_s5_34_programs_is_recorded():
    rows = {r["finding_id"]: r for r in load() if r["kind"] == "finding"}
    for fid in ("EQOA-A7-030", "EQOA-A2-027"):
        assert rows[fid]["ownership_split"] == "split"
        assert "ECS-S5-34" in rows[fid]["residual_note"]


def test_committed_output_equals_rebuild():
    out = B.outputs()
    for path, text in out.items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name} differs from the rebuild; run the builder"
    assert B.main(["--check"]) == 0


# --- proof that the checkers can fail -------------------------------------------------------------


def _findings():
    return [r for r in load() if r["kind"] == "finding"]


@pytest.mark.parametrize("mode", ["missing", "duplicate", "extra"])
def test_accounting_checker_can_fail(mode):
    expected = [r["finding_id"] for r in _findings()]
    ids = list(expected)
    if mode == "missing":
        ids.pop()
    elif mode == "duplicate":
        ids.append(ids[0])
    else:
        ids.append("EQOA-A9-999")
    assert any(accounting_errors(ids, expected).values())


def _seed(rows, fid, **changes):
    rows = copy.deepcopy(rows)
    r = next(x for x in rows if x["kind"] == "finding" and x["finding_id"] == fid)
    for k, v in changes.items():
        r[k] = v
    return rows


@pytest.mark.parametrize(
    "fid,changes,needle",
    [
        ("EQOA-A4-044", {"verdict_covers_disposition": False}, "covering independent verdict"),
        ("EQOA-A4-044", {"verdict": "FAIL"}, "covering independent verdict"),
        ("EQOA-A4-044", {"disposition": None}, "section 1.8 disposition"),
        ("EQOA-A4-044", {"disposition": "OPERATOR_ACCEPTED_LIMITATION"}, "D-2"),
        (
            "EQOA-A4-031",
            {
                "blocker": {
                    "owner": "",
                    "required_input": "x",
                    "revision": "r",
                    "unblock_route": "u",
                    "consuming_item": "c",
                }
            },
            "owner empty",
        ),
        ("EQOA-A4-031", {"blocker": None}, "blocker field"),
        ("EQOA-A4-031", {"disposition": "DELIVERED_FIX"}, "must not carry a disposition"),
        ("EQOA-A4-044", {"evidence": []}, "evidence, revision or verdict file missing"),
    ],
)
def test_row_checker_can_fail(fid, changes, needle):
    errs = row_errors(_seed(load(), fid, **changes))
    assert any(needle in e for e in errs), errs


def test_builder_fails_on_a_missing_finding(monkeypatch):
    monkeypatch.delitem(B.F, "EQOA-A4-044")
    with pytest.raises(SystemExit):
        B.build_rows()


def test_builder_fails_on_a_wrong_anchor(monkeypatch):
    area = list(B.AREAS["WB02"])
    area[4] = "0" * 40
    monkeypatch.setitem(B.AREAS, "WB02", tuple(area))
    with pytest.raises(SystemExit):
        B.build_rows()


# ---- ECS-S5-27-R1 rules -------------------------------------------------------------------------


def by_key(rows):
    return {r.get("finding_id") or r.get("carried_id") or r.get("item") or r.get("work_area"): r for r in rows}


def test_counts_statement_matches_the_rows():
    rows = load()
    c = B.settled_counts(rows)
    f = [r for r in rows if r["kind"] == "finding"]
    assert (
        c["findings_closed"] + c["findings_closed_with_residual_blockers"] + c["findings_exact_blocker"] == 51 == len(f)
    )
    assert c["areas_closed"] == sum(r["state"] == "CLOSED" for r in rows if r["kind"] == "work_area")
    text = (DIR / "CAMPAIGN_B_CLOSURE_RECORD.md").read_text(encoding="utf-8")
    assert B.counts_statement(c) in text
    assert "not closed on that basis" in text


def test_counts_statement_follows_the_data():
    c = dict(B.settled_counts(load()))
    c["areas_closed"], c["areas_not_closed"] = 3, 9
    assert "3 are closed and 9 are not" in B.counts_statement(c)


def test_every_blocker_owner_resolves_and_is_not_a_person():
    rows = load()
    assert B.unresolved_owners(rows) == []
    for r in rows:
        if r.get("blocker"):
            o = r["owner_resolution"]
            assert o["named_person_or_session"] == "none recorded" and o["atoms"]
            if r["kind"] == "finding":
                assert o["register_owner"]


def test_owner_resolution_can_fail():
    rows = _seed(load(), "EQOA-A4-031", blocker={**by_key(load())["EQOA-A4-031"]["blocker"], "owner": "Somebody Else"})
    assert B.unresolved_owners(rows)
    assert B.resolve_owner("Operator; orchestrator role") is not None
    assert B.resolve_owner("a team nobody can name") is None
    assert B.split_owner("A (x; y); B") == ["A (x; y)", "B"]


def test_ordinary_blockers_are_not_owned_by_the_operator():
    rows = by_key(load())
    for k in ("EQOA-A4-025", "EQOA-A4-042", "EQOA-A4-047", "EQOA-A7-013", "EQOA-A8-020", "WB08", "EQOA-A2-023"):
        r = next(x for x in load() if x.get("work_area") == k and x["kind"] == "work_area") if k == "WB08" else rows[k]
        assert not r["blocker"]["owner"].startswith("Operator"), k
        assert r["blocker_superseded_r1"]["owner"]


def test_every_decision_has_a_class_and_a_basis():
    for d in B.OPERATOR_DECISIONS:
        assert d[1] in ("reserved", "ordinary", "mixed"), d[0]
        assert B.DECISION_CLASS[d[0]][1], d[0]
    assert "CF-DSN-IN-ARGV" not in {d[0] for d in B.OPERATOR_DECISIONS}
    ordinary = {d[0] for d in B.OPERATOR_DECISIONS if d[1] == "ordinary"}
    assert {"A4-025", "A4-042", "A4-047", "A7-013", "A8-020", "WB08", "A2-023"} <= ordinary


def test_decision_class_checker_can_fail(monkeypatch):
    monkeypatch.delitem(B.DECISION_CLASS, "D-3")
    with pytest.raises(KeyError):
        _ = [B.DECISION_CLASS[d[0]] for d in B.OPERATOR_DECISIONS]


def test_merged_since_dossier_never_claims_an_earlier_verdict_covers_later_work():
    rows = by_key(load())
    for k in ("EQOA-A4-042", "EQOA-A2-049", "EQOA-A6-007"):
        assert rows[k]["closure_scope"]
        assert any(m["independent_verdict"].startswith(("none", "ECS-S5-21")) for m in rows[k]["merged_since_dossier"])
    prs = {m["pr"] for r in rows.values() for m in r.get("merged_since_dossier") or []}
    assert {1508, 1522, 1534, 1658, 1692, 1708, 1715, 1717, 1725} <= prs
    assert all(len(m["merge_commit"]) == 40 for r in rows.values() for m in r.get("merged_since_dossier") or [])


def test_builder_fails_when_a_verdict_names_the_later_work(monkeypatch):
    monkeypatch.setattr(
        B, "R1_VERDICT_ABSENT", (("EQOA-A4-042", f"{B.CAMPAIGN}/ECS-S5-20/V_AUD_INDEPENDENT_VERIFICATION.md", "AUD"),)
    )
    with pytest.raises(SystemExit):
        B.build_rows()


def test_s5_07_is_closed_without_blocker_text():
    r = by_key(load())["ECS-S5-07"]
    assert r["state"] == "CLOSED" and r["blocker"] is None
    assert "exact blocker" not in r["open"].lower().replace("no blocker", "")
    assert "invalidated the recorded blocker" in r["open"]


def test_w2_items_without_negative_test_show_the_gap():
    rows = by_key(load())
    for k in ("ECS-S5-04", "ECS-S5-05", "ECS-S5-08", "ECS-S5-11", "ECS-S5-12"):
        assert rows[k]["negative_test_gap"] is True and rows[k]["negative_test_files"], k
        assert "revert-and-fail" in rows[k]["negative_test_evidence"]
    assert "5 failed" in rows["ECS-S5-14"]["negative_test_evidence"]
    assert "negative_test_gap" in by_key(load())["EQOA-A3-011"]


def test_carried_rows_after_r1():
    rows = by_key(load())
    for k in ("CF-DSN-IN-ARGV", "CF-NEXUSLOOP-POSTURE"):
        r = rows[k]
        assert r["state"] == "CLOSED_WITH_RESIDUAL_BLOCKERS"
        assert all(r["blocker"].get(f) for f in BLOCKER_FIELDS)
        assert r["fix_evidence"] and r["fix_evidence"].get("run_by_r1") is False
        assert "independent verif" in r["blocker"]["required_input"]
    assert rows["CF-DW1-LOG-PATHS"]["state"] == "CLOSED" and rows["CF-DW1-LOG-PATHS"]["blocker"] is None
    s36 = rows["CF-S5-36-BLOCKERS"]
    assert s36["state"] == "EXACT_BLOCKER" and set(s36["table"]) == {"B1", "B2", "B3", "B4", "B5", "B6"}
    assert "in progress" not in rows["CF-NEXUSLOOP-POSTURE"]["summary"]


def test_local_path_rule_can_fail():
    assert B.local_path_leaks(
        {"a.log": "worktree D:\\Projekty\\x", "b.log": "C:\\Users\\someone\\uv", "c.log": "ok <worktree>"}
    ) == ["a.log", "b.log"]
    for p in sorted((DIR / "doable_work").glob("*.log")) + sorted((DIR / "doable_work").glob("*.jsonl")):
        assert not B.LOCAL_PATH.search(p.read_text(encoding="utf-8")), p.name


def test_builder_fails_on_a_local_path_in_a_log(monkeypatch):
    monkeypatch.setattr(B, "LOCAL_PATH", __import__("re").compile("passed"))
    with pytest.raises(SystemExit):
        B.build_rows()


def test_follow_up_list_names_file_change_test_and_owner():
    assert len(B.R1_FOLLOW_UP) >= 12
    for row in B.R1_FOLLOW_UP:
        assert all(str(c).strip() for c in row), row
