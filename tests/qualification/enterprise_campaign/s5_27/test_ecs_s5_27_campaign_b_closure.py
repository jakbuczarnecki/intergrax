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
