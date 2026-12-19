# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P28: the second Operator package lists every open row once and edits no register row."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
QUAL = ROOT / "docs/project/maintainers/qualification"
PKG = QUAL / "arch_freeze_program/eder_triage/EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl"
REG = QUAL / "enterprise_debt_register/register.jsonl"


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_every_open_row_is_listed_exactly_once() -> None:
    rows = [r for r in _jl(PKG) if r["kind"] == "row"]
    ids = [r["reg_id"] for r in rows]
    assert len(ids) == len(set(ids))
    # rows may have left the open set after this package was written; listed rows must exist in the register
    reg = {r["reg_id"]: r for r in _jl(REG)}
    assert set(ids) <= set(reg)
    still_open = {k for k, v in reg.items() if v["lifecycle_state"] in ("INGESTED", "TRIAGED")}
    assert still_open <= set(ids) or len(still_open - set(ids)) == 0


def test_card_rows_exist_and_undecided_values_carry_a_reason() -> None:
    recs = _jl(PKG)
    ids = {r["reg_id"] for r in recs if r["kind"] == "row"}
    for c in (r for r in recs if r["kind"] == "card"):
        assert set(c["rows"]) <= ids
        assert not set(c["rows"]) & set(c["excluded"])
    for r in (x for x in recs if x["kind"] == "row"):
        for key in r["undecided"]:
            assert r["proposal"][key][1]


_RS = {"UNRATED": -1, "INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "BLOCKER": 4}
_RI = {"UNKNOWN": -1, "NONE": 0, "CONDITIONS": 1, "BLOCKS": 2}
_RA = {"tbd": -1, "no": 0, "yes": 1}


def test_c1_lists_only_rows_with_an_open_and_not_weaker_survivor() -> None:
    recs = _jl(PKG)
    by = {r["reg_id"]: r for r in recs if r["kind"] == "row"}
    c1 = next(c for c in recs if c["kind"] == "card" and c["card"] == "C1")
    assert c1["rows"]
    for rid in c1["rows"]:
        r = by[rid]
        det = r["c1"]["survivor_detail"]
        assert det and r["c1"]["on_card"] and not r["c1"]["off"]
        for sv, d in det.items():
            assert d["state"] not in ("EXCEPTION_ACCEPTED", "CLOSED"), (rid, sv)
            assert _RS[d["severity"]] >= _RS[r["severity"]], (rid, sv)
            assert _RI[d["impact"]] >= _RI[r["impact"]], (rid, sv)
            assert _RA[d["audit"]] >= _RA[r["audit_need"]], (rid, sv)
    for r in by.values():
        if r["c1"] and not r["c1"]["on_card"]:
            assert r["reg_id"] not in c1["rows"] and r["c1"]["off"]


def test_c4_rows_have_question_options_recommendation_and_consequence() -> None:
    recs = _jl(PKG)
    by = {r["reg_id"]: r for r in recs if r["kind"] == "row"}
    c4 = next(c for c in recs if c["kind"] == "card" and c["card"] == "C4")
    assert c4["rows"]
    for rid in c4["rows"]:
        q = by[rid]["c4"]
        for key in ("question", "options", "recommendation", "consequence", "cite"):
            assert q[key] and len(str(q[key])) > 20, (rid, key)
    c3 = next(c for c in recs if c["kind"] == "card" and c["card"] == "C3")
    for rid in c3["rows"]:
        assert all(by[rid]["c3"][k] for k in ("risk", "evidence", "review", "later_task", "rec"))


def test_every_row_has_a_next_action_and_none_impact_is_labelled() -> None:
    for r in (x for x in _jl(PKG) if x["kind"] == "row"):
        assert r["next_action"]
        imp = r["proposal"].get("impact")
        if imp and imp[0] == "NONE" and r["route"] in ("R1", "R2", "R3", "R4") and not imp[1].startswith("dossier"):
            assert imp[1].startswith("CONDITIONAL"), r["reg_id"]


def test_product_work_verdicts_are_complete_and_c5_asks_for_no_r5_row() -> None:
    recs = _jl(PKG)
    rows = {r["reg_id"]: r for r in recs if r["kind"] == "row"}
    pw = {k: r["product_work"] for k, r in rows.items() if r["product_work"]}
    allowed = {"FIXED_AT_HEAD", "LIVE_PRODUCT", "NOT_PRODUCT", "UNDECIDED"}
    assert len(pw) >= 56
    for k, w in pw.items():
        assert w["verdict"] in allowed, k
        assert w["evidence"].strip(), k
        assert w["checked"] in ("RERUN", "READ", "P25"), k
        if w["verdict"] in ("LIVE_PRODUCT", "UNDECIDED"):
            assert w["fix"].strip() and w["size"].strip() and w["freeze_relevance"].strip(), k
        if w["verdict"] == "LIVE_PRODUCT":
            assert ".py:" in w["evidence"], k
    for rid in ("EDER-D-0125", "EDER-D-0163", "EDER-D-0742", "EDER-D-0740", "EDER-F-0116", "EDER-D-0646"):
        assert rid in pw
    code_rows = [
        k for k, r in rows.items() if r["route"] == "R5" and (r["scope_original"] or "").startswith(("code", "tests"))
    ]
    assert code_rows
    assert all(k in pw for k in code_rows)
    c5 = next(c for c in recs if c["kind"] == "card" and c["card"] == "C5")
    assert all(rows[k]["route"] != "R5" for k in c5["rows"])


PRODUCT_CHECK_TIP = "008513a0e676a01de4e548a419035b394460ef28"
GONE_AT_TIP = {"intergrax/agents/uaep.py"}  # stated as no longer existing in the F-0115 evidence
PATH_RE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.(?:py|md|json|jsonl|txt|yaml|yml))")


def _exists(path: str) -> bool:
    tip = subprocess.run(["git", "cat-file", "-e", f"{PRODUCT_CHECK_TIP}:{path}"], cwd=ROOT, capture_output=True)  # noqa: S603, S607
    if tip.returncode == 0:
        return True
    probe = subprocess.run(["git", "cat-file", "-e", PRODUCT_CHECK_TIP], cwd=ROOT, capture_output=True)  # noqa: S603, S607
    if probe.returncode != 0:  # shallow clone without the tip: fall back to the working tree
        return (ROOT / path).exists()
    return False


def test_every_path_cited_in_product_work_exists_at_the_checked_tip() -> None:
    rows = [r for r in _jl(PKG) if r["kind"] == "row" and r["product_work"]]
    missing: list[str] = []
    for r in rows:
        w = r["product_work"]
        for path in set(PATH_RE.findall(w["evidence"] + " " + w["fix"])):
            if path in GONE_AT_TIP and "no longer exists" in w["evidence"]:
                continue
            if not _exists(path):
                missing.append(f"{r['reg_id']}: {path}")
    assert not missing, missing


def test_fixed_at_head_rows_ask_nobody_for_code() -> None:
    recs = _jl(PKG)
    cards = {c["card"]: set(c["rows"]) for c in recs if c["kind"] == "card"}
    for r in (x for x in recs if x["kind"] == "row" and x["product_work"]):
        if r["product_work"]["verdict"] != "FIXED_AT_HEAD":
            continue
        assert not (r["scope"] or "").startswith(("code", "tests")), r["reg_id"]
        assert not any(r["reg_id"] in v for k, v in cards.items() if k in ("C4", "C7")), r["reg_id"]
        assert "no code to write" in r["next_action"], r["reg_id"]
