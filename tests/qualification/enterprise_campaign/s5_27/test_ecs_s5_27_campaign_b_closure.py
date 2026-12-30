# ruff: noqa: E501
"""ECS-S5-27: Campaign B closure accounting (13 W2 items, 12 work areas, 51 findings).

The test loads the committed builder and the committed output. It fails on a missing, duplicated or
unverified row, and the seeded tests prove that the checker itself can fail.
"""

import copy
import importlib.util
import json
import re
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
    assert parts["c"]["state"] == "EXACT_BLOCKER"
    for k in "bd":
        assert parts[k]["state"] == "CLOSED" and parts[k]["disposition"] == "OPERATOR_ACCEPTED_LIMITATION"
        assert parts[k]["accepted_limitation_decision"] == "OPD-115"
        assert "originals are found" in parts[k]["unblock_route"] and "not a fix" in parts[k]["unblock_route"]
    for k in "bcd":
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
            "EQOA-A4-015",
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
        ("EQOA-A4-015", {"blocker": None}, "blocker field"),
        ("EQOA-A4-015", {"disposition": "DELIVERED_FIX"}, "must not carry a disposition"),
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
    rows = _seed(load(), "EQOA-A4-015", blocker={**by_key(load())["EQOA-A4-015"]["blocker"], "owner": "Somebody Else"})
    assert B.unresolved_owners(rows)
    assert B.resolve_owner("Operator; orchestrator role") is not None
    assert B.resolve_owner("a team nobody can name") is None
    assert B.split_owner("A (x; y); B") == ["A (x; y)", "B"]


def test_ordinary_blockers_are_not_owned_by_the_operator():
    rows = by_key(load())
    for k in ("EQOA-A4-025", "EQOA-A4-047", "EQOA-A7-013", "EQOA-A8-020", "WB08", "EQOA-A2-023"):
        r = next(x for x in load() if x.get("work_area") == k and x["kind"] == "work_area") if k == "WB08" else rows[k]
        assert not r["blocker"]["owner"].startswith("Operator"), k
        assert r["blocker_superseded_r1"]["owner"]


def test_every_decision_has_a_class_and_a_basis():
    for d in B.OPERATOR_DECISIONS:
        assert d[1] in ("reserved", "ordinary", "mixed"), d[0]
        assert B.DECISION_CLASS[d[0]][1], d[0]
    assert "CF-DSN-IN-ARGV" not in {d[0] for d in B.OPERATOR_DECISIONS}
    ordinary = {d[0] for d in B.OPERATOR_DECISIONS if d[1] == "ordinary"}
    assert {"A4-025", "A4-042", "A4-047", "A7-013", "A8-020", "WB08"} <= ordinary
    # R2: A2-023 keeps only the full prod_q run (Operator-mode or CI); A4-015 option B is a requirement change
    assert {d[0]: d[1] for d in B.OPERATOR_DECISIONS}["A2-023"] == "mixed"
    assert {d[0]: d[1] for d in B.OPERATOR_DECISIONS}["A4-015"] == "mixed"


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
        assert rows[k]["negative_test_files"], k
        assert "revert-and-fail" in rows[k]["negative_test_evidence"]
        assert "R2:" in rows[k]["negative_test_evidence"] and rows[k]["negative_test_status_r2"], k
    # R2: the gap is closed only where DW3 repeated the red control (CONFIRMED); CONFIRMED_SCOPED keeps it
    for k in ("ECS-S5-04", "ECS-S5-08", "ECS-S5-12"):
        assert rows[k]["negative_test_gap"] is False and rows[k]["dw3_verification"]["result"] == "CONFIRMED", k
    for k in ("ECS-S5-05", "ECS-S5-11"):
        assert rows[k]["negative_test_gap"] is True and rows[k]["dw3_verification"]["result"] == "CONFIRMED_SCOPED", k
    assert "5 failed" in rows["ECS-S5-14"]["negative_test_evidence"]
    assert "negative_test_gap" in by_key(load())["EQOA-A3-011"]


def test_carried_rows_after_r1():
    rows = by_key(load())
    r = rows["CF-NEXUSLOOP-POSTURE"]  # closed by verdict 4 (R4)
    assert r["state"] == "CLOSED" and r["blocker"] is None
    assert r["fix_evidence"]
    assert "PR 1811" in r["closure_basis"] and "INDEPENDENT_VERDICT_4.md" in r["closure_basis"]
    assert r["state_before_r4"] == "CLOSED_WITH_RESIDUAL_BLOCKERS" and r["blocker_before_r4"]
    ds = rows["CF-DSN-IN-ARGV"]  # closed by verdict 3 (R3), with the scope it states
    assert ds["state"] == "CLOSED" and ds["blocker"] is None
    assert "tests/qualification/dist_scale_x/*.py only" in ds["closure_scope"] + ds["residual_note"]
    assert "INDEPENDENT_VERDICT_3.md" in ds["closure_basis"]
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


# ---- ECS-S5-27-R2 rules (answers INDEPENDENT_VERDICT_2.md) ---------------------------------------------

OPERATOR_ACT = __import__("re").compile(r"Operator (assigns|names|designates)")
HEX_REV = __import__("re").compile(r"[0-9a-f]{9,40}")


def row_key(r):
    return r.get("finding_id") or r.get("carried_id") or r.get("candidate_id") or r.get("work_area") or r["item"]


def owner_contradictions(rows):
    """A row must not say the Operator assigns an owner while its owner or route says the orchestrator does."""
    errs = []
    for r in rows:
        b = r.get("blocker")
        if not b:
            continue
        if OPERATOR_ACT.search(b["required_input"]) and "orchestrator" in (b["owner"] + b["unblock_route"]).lower():
            errs.append(
                f"{row_key(r)}: required_input says the Operator assigns; owner or route says the orchestrator does"
            )
    return errs


def blocker_errors(rows):
    """Every exact blocker (and every residual) names input, owner, revision and unblocking input."""
    errs = []
    for r in rows:
        if r["state"] not in ("EXACT_BLOCKER", "CLOSED_WITH_RESIDUAL_BLOCKERS"):
            continue
        b = r.get("blocker") or {}
        for f in ("owner", "required_input", "revision", "unblock_route"):
            if not str(b.get(f) or "").strip():
                errs.append(f"{row_key(r)}: blocker field {f} empty")
        if str(b.get("revision") or "").strip() and not HEX_REV.fullmatch(b["revision"]):
            errs.append(f"{row_key(r)}: revision is not a commit")
    return errs


def not_ancestors(commits):
    """Commits that are not an ancestor of HEAD; None when the checkout is shallow or git is missing."""
    import shutil
    import subprocess

    if shutil.which("git") is None:
        return None
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if shallow.returncode != 0 or shallow.stdout.strip() == "true":
        return None
    return sorted(
        c
        for c in commits
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=ROOT, capture_output=True, check=False
        ).returncode
        != 0
    )


def cited_commits(rows):
    out = set()
    for r in rows:
        out |= {m["merge_commit"] for m in r.get("merged_since_dossier") or []}
    return out


def test_builder_check_is_green():
    assert B.main(["--check"]) == 0


def test_dsn_guard_anchor_names_the_real_test():
    guard = (ROOT / "tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py").read_text(
        encoding="utf-8"
    )
    assert "def test_no_worker_or_caller_passes_a_dsn_in_argv" in guard
    r = by_key(load())["CF-DSN-IN-ARGV"]
    text = json.dumps(r)
    assert "test_no_worker_or_caller_passes_a_dsn_in_argv" in text
    assert "passes_a_dsn_flag" not in text
    assert "passes_a_dsn_flag" not in (DIR / "build_campaign_b_closure.py").read_text(encoding="utf-8")


def test_no_row_says_the_operator_assigns_while_the_route_says_the_orchestrator_does():
    assert owner_contradictions(load()) == []


def test_owner_contradiction_check_can_fail():
    rows = copy.deepcopy(load())
    r = by_key(rows)["EQOA-A4-047"]
    r["blocker"]["required_input"] = "The Operator names the owner of scenario contracts."
    r["blocker"]["owner"] = "orchestrator role"
    assert len(owner_contradictions(rows)) == 1


def test_every_exact_blocker_has_input_owner_revision_and_unblocking_input():
    rows = load()
    assert blocker_errors(rows) == []
    assert sum(r["state"] == "EXACT_BLOCKER" for r in rows if r["kind"] == "finding") == 30


@pytest.mark.parametrize("field", ["owner", "required_input", "revision", "unblock_route"])
def test_blocker_check_can_fail(field):
    rows = copy.deepcopy(load())
    by_key(rows)["EQOA-A4-015"]["blocker"][field] = "  "
    assert any("EQOA-A4-015" in e for e in blocker_errors(rows))


def test_blocker_check_refuses_a_revision_that_is_not_a_commit():
    rows = copy.deepcopy(load())
    by_key(rows)["EQOA-A4-015"]["blocker"]["revision"] = "development"
    assert blocker_errors(rows) == ["EQOA-A4-015: revision is not a commit"]


def test_every_cited_merge_commit_is_an_ancestor_of_head():
    commits = cited_commits(load())
    assert len(commits) >= 15
    bad = not_ancestors(commits)
    if bad is None:
        pytest.skip("shallow checkout or no git: ancestry cannot be checked")
    assert bad == []


def test_ancestor_check_can_fail():
    bad = not_ancestors({"0" * 40})
    if bad is None:
        pytest.skip("shallow checkout or no git: ancestry cannot be checked")
    assert bad == ["0" * 40]


def test_r2_counts_are_unchanged_and_no_state_moved():
    rows = load()
    f = [r for r in rows if r["kind"] == "finding"]
    states = {s: sum(r["state"] == s for r in f) for s in {r["state"] for r in f}}
    assert states == {"CLOSED": 18, "CLOSED_WITH_RESIDUAL_BLOCKERS": 3, "EXACT_BLOCKER": 30}
    assert sum(r["kind"] == "w2_item" for r in rows) == 13 and sum(r["kind"] == "work_area" for r in rows) == 12


def test_r2_cites_the_later_prs_and_they_are_in_the_cited_set():
    prs = {m["pr"] for r in load() for m in r.get("merged_since_dossier") or []}
    assert {1733, 1734, 1735, 1739, 1746, 1751, 1760, 1764, 1768, 1769} <= prs
    assert 1742 not in prs  # PR 1742 is ECS-S5-30-R1 (Campaign C), not a PRODV correction


def test_a4_015_is_reduced_to_rows_8_and_46():
    r = by_key(load())["EQOA-A4-015"]
    b = r["blocker"]
    assert r["state"] == "EXACT_BLOCKER"
    assert "rows 8 and 46" in b["owner"] + b["required_input"]
    assert "option A" in b["required_input"] and "option B" in b["required_input"]


def test_carried_and_w2_residuals_cite_the_later_verdicts():
    rows = by_key(load())
    nl, ds, w13 = rows["CF-NEXUSLOOP-POSTURE"], rows["CF-DSN-IN-ARGV"], rows["ECS-S5-13"]
    assert {1735, 1751, 1764, 1769} <= {m["pr"] for m in nl["merged_since_dossier"]}
    assert nl["state"] == "CLOSED" and nl["blocker"] is None  # closed by verdict 4 (R4)
    assert {1800, 1811} <= {m["pr"] for m in nl["merged_since_dossier"]}
    assert {1735, 1739, 1760} <= {m["pr"] for m in ds["merged_since_dossier"]}
    assert ds["blocker"] is None  # closed by verdict 3 (R3)
    current = {k: v for k, v in w13.items() if "superseded" not in k}
    assert "PR 1725 has no independent verification" not in json.dumps(current)
    assert "E4" in w13["blocker"]["required_input"]


def test_dw3_is_cited_with_its_exact_scope_and_nothing_is_upgraded():
    rows = by_key(load())
    got = {k: rows[k]["dw3_verification"]["result"] for k in rows if rows[k].get("dw3_verification")}
    assert got["EQOA-A4-042"] == "CONFIRMED" and got["EQOA-A2-049"] == "CONFIRMED"
    assert {k for k, v in got.items() if v == "CONFIRMED"} - {"EQOA-A3-011"} == {"EQOA-A4-042", "EQOA-A2-049"} | {
        k for k, v in got.items() if v == "CONFIRMED" and k.startswith("ECS-")
    }
    assert all(
        v in {"CONFIRMED", "CONFIRMED_SCOPED"}
        for k, v in got.items()
        if k.startswith(("EQOA-A4-04", "EQOA-A2-049", "EQOA-A5", "EQOA-A6"))
    )
    assert rows["EQOA-A5-002"]["state"] == "CLOSED" and rows["EQOA-A2-043"]["state"] == "EXACT_BLOCKER"


def test_owner_assignments_of_2026_12_13_are_recorded_as_orchestrator_assignments():
    rows = by_key(load())
    for k in ("EQOA-A4-025", "EQOA-A4-047"):
        assert "2026-12-13" in rows[k]["blocker"]["owner"], k
        assert not rows[k]["blocker"]["owner"].startswith("Operator"), k
    a42 = rows["EQOA-A4-042"]  # verdict 4 found the comments right: no owner is needed any more
    assert a42["state"] == "CLOSED" and a42["blocker"] is None


def test_wb08_lists_every_module_with_its_owner_item():
    wb08 = next(r for r in load() if r["kind"] == "work_area" and r["work_area"] == "WB08")
    assert not wb08["blocker"]["owner"].startswith("orchestrator")
    assert "OWN-" not in json.dumps(wb08["blocker"]).replace("ECS-S5-22-OWN-01..24 are dropped", "")
    assert len(B.wb08_module_owner_items()) == 24


def test_a3_019_is_stated_per_hrn_row_and_a2_043_per_surface():
    rows = by_key(load())
    text = json.dumps(rows["EQOA-A3-019"])
    for n in range(1, 9):
        assert f"HRN-0{n}" in text
    assert "HARNESS-W4" in json.dumps(rows["EQOA-A2-043"])
    assert "ECS-S6-01" in json.dumps(rows["EQOA-A2-043"])


def test_cf_s5_36_blockers_restates_each_underlying_blocker():
    r = by_key(load())["CF-S5-36-BLOCKERS"]
    text = json.dumps(r)
    for b in ("B1", "B2", "B3", "B4", "B5", "B6"):
        assert b in text


def test_md_scan_covers_markdown_and_can_fail(tmp_path):
    (tmp_path / "a.md").write_text("see D:\\Projekty\\x\\y", encoding="utf-8")
    (tmp_path / "b.md").write_text("clean", encoding="utf-8")
    hits = B.md_scan(tmp_path, {})
    assert "a.md" in json.dumps(hits, default=str) and "b.md" not in json.dumps(hits, default=str)
    lp = by_key(load())["CF-DW1-LOG-PATHS"]
    assert ".md" in json.dumps(lp["md_scan"]) and "DW1_INDEPENDENT_VERDICT.md" in json.dumps(lp["md_scan"])
    assert "ce8b857c1" in json.dumps(by_key(load())["EQOA-A2-024"]["closure_scope"])


# R3 (verdict 3): rules that can regress.
V3_FILE = DIR / "INDEPENDENT_VERDICT_3.md"


def stale_strings(rows):
    """Strings that later evidence overtook (V3-5, V3-6)."""
    by = {row_key(r): r for r in rows}
    errs = []
    for k, bad in (
        ("EQOA-A3-011", "no seeded negative"),
        ("EQOA-A5-002", "38 passed, 0 skipped with the extras. The separate"),
        ("EQOA-A4-020", "with no seeded negative control"),
    ):
        text = by[k]["summary"] + " " + str(by[k].get("residual_note") or "")
        if bad.lower() in text.lower():
            errs.append(f"{k}: stale text {bad!r}")
    for r in rows:
        for m in r.get("merged_since_dossier") or []:
            if "to be verified by verdict 3" in m["independent_verdict"]:
                errs.append(f"{row_key(r)}: PR {m['pr']} still waits for verdict 3, which exists")
    return errs


def test_no_text_that_later_evidence_overtook():
    assert stale_strings(load()) == []


def test_stale_text_check_can_fail():
    rows = copy.deepcopy(load())
    by = {row_key(r): r for r in rows}
    by["EQOA-A3-011"]["summary"] = "the proof has no seeded negative."
    by["ECS-S5-13"]["merged_since_dossier"][-1]["independent_verdict"] = (
        "none: producer work, to be verified by verdict 3"
    )
    assert len(stale_strings(rows)) == 2


def test_no_blocker_is_owned_by_the_orchestrator():
    assert B.orchestrator_owned_blockers(load()) == []


@pytest.mark.parametrize(
    "owner",
    [
        "orchestrator (role: one owner item per module)",
        "ECS-S6-01 executor (orchestrator role; ECS-S5-34 B3 inventory run)",
        "an independent verifier designated by the orchestrator role",
    ],
)
def test_orchestrator_owner_check_can_fail(owner):
    row = {"kind": "finding", "finding_id": "X", "blocker": {"owner": owner}}
    assert B.orchestrator_owned_blockers([row]) != []
    ok = {
        "kind": "finding",
        "finding_id": "X",
        "blocker": {"owner": "Memory domain owner; the orchestrator role routes the ordinary parts"},
    }
    assert B.orchestrator_owned_blockers([ok]) == []


def test_wb08_owners_come_from_tracked_sources_and_the_gap_is_one_decision():
    items = B.wb08_module_owner_items()
    assert len(items) == 24 and len({o["module"] for o in items}) == 24
    named = [o for o in items if o["owner"]]
    open_ = [o for o in items if not o["owner"]]
    assert len(named) == 20 and len(open_) == 4
    assert {o["owner"] for o in named} == {"Memory domain owner", "Context Engineering owner"}
    assert all(o["owner_source"].strip() for o in items)
    assert not any("orchestrator" in (o["owner"] or "").lower() for o in items)
    text = (DIR.parent / "ECS-S5-22" / "MODULE_OWNERS.md").read_text(encoding="utf-8")
    for o in items:
        assert f"`{o['module']}`" in text
    assert "The one missing decision" in text and "Taken by: the Operator" in text
    wb08 = next(r for r in load() if r["kind"] == "work_area" and r["work_area"] == "WB08")
    assert "ECS-S5-22/MODULE_OWNERS.md" in wb08["blocker"]["required_input"]
    assert "Operator" in wb08["blocker"]["owner"]


def test_wb08_owner_derivation_fails_when_a_source_moves(monkeypatch):
    monkeypatch.setattr(B, "ROLE_REGISTRY", "governance/agent-control-plane/role_registry.yaml")
    real = B.read
    monkeypatch.setattr(
        B, "read", lambda p: real(p).replace("Memory domain owner", "Someone") if p == B.MATRIX else real(p)
    )
    with pytest.raises(SystemExit):
        B.wb08_module_owner_items()


def test_b1_names_the_measured_revision_and_the_paths():
    s36 = by_key(load())["CF-S5-36-BLOCKERS"]
    b1 = next(b for b in s36["blockers_restated"] if b["id"] == "B1")
    assert b1["revision"] == B.R4_BASE and len(B.R4_BASE) == 40
    assert B.R4_BASE == "beb52a902a8dec69775102a8abfc4d94420d682d"
    assert "historical_evidence_invalidation_violations" in b1["input"]
    assert "sqlite_provider_invocation_store.py" in b1["input"] and "is scoped by a path-exact" in b1["input"]
    assert "may have changed this" not in b1["input"] and "not re-established" not in b1["input"]
    assert s36["state"] == "EXACT_BLOCKER"


def test_b1_lists_every_unscoped_production_path_and_the_count_matches_the_list():
    s36 = by_key(load())["CF-S5-36-BLOCKERS"]
    b1 = next(b for b in s36["blockers_restated"] if b["id"] == "B1")
    paths = list(B.B1_ALL_PATHS)
    assert len(paths) == 32 and len(set(paths)) == 32  # no duplicate; V4-1 was a count that did not match the list
    assert B.B1_COUNTS == {"intergrax": 30, "agents": 0, "applications": 2}
    assert sum(B.B1_COUNTS.values()) == len(paths)
    assert sum(p.startswith("intergrax/") for p in paths) == 30
    assert sum(p.startswith("applications/") for p in paths) == 2
    assert not any(p.startswith("agents/") for p in paths)
    for text in (b1["input"], by_key(load())["CF-S5-36-BLOCKERS"]["summary"] + json.dumps(s36["blockers_restated"])):
        for p in paths:
            assert p in text, p
    assert "32 unscoped production paths: 30 under intergrax/" in b1["input"]
    stated = int(b1["input"].split(" unscoped production paths")[0].split()[-1])
    assert stated == len(paths)
    assert " 2 unscoped production paths" not in b1["input"]
    stated_everywhere = re.findall(r"(\d+) unscoped production paths", json.dumps(s36))
    assert stated_everywhere and set(stated_everywhere) == {str(len(paths))}, stated_everywhere
    record = (DIR / "CAMPAIGN_B_CLOSURE_RECORD.md").read_text(encoding="utf-8")
    assert set(re.findall(r"(\d+) unscoped production paths", record)) == {str(len(paths))}
    for p in paths:
        assert p in record, p


def test_operator_decisions_settle_the_transcribed_confirmations():
    rows = by_key(load())
    for k, sha, decision in (
        ("EQOA-A4-031", B.M1781, "OPD-134"),
        ("EQOA-A4-040", B.M1780, "OPD-135"),
        ("EQOA-A2-049", None, "OPD-136"),
    ):
        r = rows[k]
        assert r["state"] == "CLOSED" and r["blocker"] is None, k
        assert r["settled_by_decision"] == decision and decision in r["closure_basis"], k
        assert r["state_before_r5"] == "CLOSED_WITH_RESIDUAL_BLOCKERS" and r["blocker_before_r5"], k
        if sha:
            assert r["disposition"] == "DELIVERED_FIX" and r["verdict"] == "CONFIRMED_SCOPED", k
            assert r["verdict_covers_disposition"] is True, k
            assert "INDEPENDENT_VERDICT_4.md" in r["closure_basis"], k
            assert any(m["merge_commit"] == sha for m in r["merged_since_dossier"]), k
    a431 = rows["EQOA-A4-031"]
    assert a431["revision"] == B.D01_SHA and B.D01_TEST in a431["closure_basis"]
    assert "accepted_limitation_decision" not in a431 or a431["accepted_limitation_decision"] is None
    assert rows["EQOA-A4-040"]["accepted_limitation_decision"] == "OPD-135"
    assert rows["EQOA-A2-049"]["accepted_limitation_decision"] == "OPD-136"
    assert "reopen when the gap lets a real defect through" in rows["EQOA-A2-049"]["closure_scope"]
    for k, decision in (("EQOA-A7-013", "OPD-124"), ("EQOA-A7-028", "OPD-126")):
        assert rows[k]["state"] == "EXACT_BLOCKER" and decision in rows[k]["blocker"]["required_input"], k
    d07 = rows["EQOA-A2-049"]
    assert "Not covered: the known miss of the NT-07 detector scope" in d07["closure_scope"]
    assert "AF-PKG2-D07" in d07["residual_note"] and "not widened" in d07["residual_note"]
    assert "AF-PKG2-D07" in rows["EQOA-A2-027"]["blocker"]["owner"] and rows["EQOA-A2-027"]["state"] == "EXACT_BLOCKER"
    assert "count scope" in rows["EQOA-A4-040"]["residual_note"].lower()
    assert "7 uvicorn.run call sites" in rows["EQOA-A4-040"]["residual_note"]
    assert "proof_infrastructure" in rows["EQOA-A4-040"]["residual_note"]
    ods = {d[0]: d for d in B.OPERATOR_DECISIONS}
    assert "PR 1781" in ods["OD-031"][3] and "PR 1780" in ods["D-3"][3] and "D-07" in ods


def test_a4_042_is_closed_by_verdict_4_and_env_example_is_annotated():
    r = by_key(load())["EQOA-A4-042"]
    assert r["state"] == "CLOSED" and r["blocker"] is None
    assert "INDEPENDENT_VERDICT_4.md" in r["closure_basis"] and "remark R-4" in r["closure_basis"]
    assert "verified by verdict 4" in r["closure_scope"]
    env = (ROOT / ".env.example").read_text(encoding="utf-8")
    lines = env.splitlines()
    i = lines.index("INTERGRAX_DEFAULT_LANGUAGE=pl")
    assert lines[i - 1].startswith("#") and "Polish EXAMPLE" in "\n".join(lines[max(0, i - 10) : i])
    for v in (
        "INTERGRAX_DEFAULT_LOCALE=pl-PL",
        "INTERGRAX_DEFAULT_REGION=pl-PL",
        "INTERGRAX_DEFAULT_TIMEZONE=Europe/Warsaw",
    ):
        assert v in lines
    assert "en-US" in env and "UTC" in env


def test_wb08_owner_labels_resolve():
    assert B.unresolved_owners(load()) == []
    assert B.resolve_owner(
        "Memory domain owner (18 modules); Context Engineering owner (2 modules); Operator (4 modules)"
    )
    assert B.resolve_owner("Nobody in particular") is None


def test_ecs_s5_13_route_says_what_verdict_4_read():
    w13 = by_key(load())["ECS-S5-13"]
    route = w13["blocker"]["unblock_route"]
    assert "verdict 4 (PR 1816) read the LKW-2 and LKW-3 diffs of PR 1739" in route
    assert "read no LKW diff" not in route and "verdict 4 reads" not in route
    assert "test_slack_companion_active_work.py" in route and "test_injected_sync_runtime_ownership.py" in route
    ri = w13["blocker"]["required_input"]
    assert "PR 1809 (74d5e8e7c) narrows E4" in ri and "Still missing for E4" in ri
    assert 1809 in {m["pr"] for m in w13["merged_since_dossier"]}
    for f in ("test_slack_companion_active_work.py", "test_injected_sync_runtime_ownership.py"):
        assert (ROOT / "applications/local_workspace_application/tests/hosting" / f).exists()


def test_the_record_has_the_v3_table():
    text = (DIR / "CAMPAIGN_B_CLOSURE_RECORD.md").read_text(encoding="utf-8")
    for n in range(1, 8):
        assert f"| V3-{n} |" in text
    assert "### 4.8 Settlement of verdict 3 (R3)" in text and V3_FILE.exists()


def test_verdict_5_wording_remarks_are_settled():
    """V5-R5-4, V5-R5-5, V5-R5-8: wording and the blank residual note only."""
    rows = {r["finding_id"]: r for r in load() if r["kind"] == "finding"}
    a713 = rows["EQOA-A7-013"]
    assert a713["r4_point7"]["class"] == "elevated path"
    assert "Class: elevated path" in a713["blocker"]["required_input"]
    assert "Class: protected path" not in a713["blocker"]["required_input"]
    residual = [r for r in rows.values() if r.get("blocker_kind") == "residual"]
    assert residual and all(r["residual_note"].strip() for r in residual)
    assert "ambient" in rows["EQOA-A4-025"]["residual_note"]
    record = (DIR / "CAMPAIGN_B_CLOSURE_RECORD.md").read_text(encoding="utf-8")
    assert "Decided as transcribed" not in record
    assert "Transcribed as (AF-PKG2-D01" in record and "Transcribed as (AF-PKG2-D02" in record
