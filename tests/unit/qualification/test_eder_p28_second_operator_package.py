# © Artur Czarnecki. All rights reserved.
"""AFS-W2-03-P28: the second Operator package lists every open row once and edits no register row."""

from __future__ import annotations

import json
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
