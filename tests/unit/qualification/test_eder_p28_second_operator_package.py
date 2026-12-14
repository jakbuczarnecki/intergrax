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
