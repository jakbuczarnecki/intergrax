#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501

"""AFS-W2-03-P30 (PR A): build ``EDER_REGISTER_EDITS_AFS_W2_03_P30_A.jsonl`` from the P28 proposal.

Takes the unconditional ``row_edit`` edits and the ``survivor_raise`` records of
``EDER_P28_AGENT_EDITS_PROPOSED.jsonl`` and, per row, writes the fields to set against the register as it is now.
Conditional edits (232 impact edits that wait for a named review) are not built here. Nothing is lowered; an edit
whose target is not above the current value is dropped and listed. Severity edits are not built: ``severity_source`` is an enum and none of its values is true for an agent rating, so
they are listed and left to the Operator PR.

Audit-need edits follow the classes in AUDIT_CLASSES (decision record, section 2a); rows decided by none stay tbd.

Usage (repository root)::

    python <this file> [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from apply_eder_agent_edits_p30 import DEFAULT_REGISTER, row_hash

HERE = Path(__file__).resolve().parent
PROPOSED = HERE / "EDER_P28_AGENT_EDITS_PROPOSED.jsonl"
OUT = HERE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_A.jsonl"
RANK = {
    "severity": {"INFO": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "BLOCKER": 4, "UNRATED": -1},
    "frz_arch_freeze_impact": {"NONE": 0, "CONDITIONS": 1, "BLOCKS": 2, "UNKNOWN": -1},
    "needs_independent_audit": {"no": 0, "yes": 1, "tbd": -1},
}
GROUP = "AGENT_A"
REC = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_OPERATOR_DECISION_RECORD_AFS_W2_03_P30.md"
# Evidence lines appended to ``current_head_evidence`` (a list); each cites a section of the P30 decision record.
EVIDENCE = {
    "EDER-D-0083": f"AFS-W2-03-P30 {REC} section 3: host last boot 2026-12-11T02:29:18+01:00 is after the entry HK-01 (commit 2a7aec93d, 2026-11-08T11:59:36+01:00); no process with pid 65368; every running pytest tree created 2026-12-14 (read-only measurement by the orchestrator, 2026-12-14T17:04:50+01:00). Evidence only, not a closure: a non-author reader must close it.",
    "EDER-D-0082": f"AFS-W2-03-P30 {REC} section 4: scripts/enterprise_audit/iiac_baseline_promotion.py (_verify_delegation, lines 203-259) meets Q-12 part (1); parts (2) and (3) are a reported gap (evol_x_closure_publication_preflight.py lines 400-401, 910 match only the literal operator form); no second mechanism.",
    "EDER-F-0204": f"AFS-W2-03-P30 {REC} section 5: the delegation record .tmp/session/cert-campaign/SIGNING/DELEGATION_2026-11-07_MASTER.md was not found in this worktree or the main checkout; it cannot be published; option B applies.",
    "EDER-D-0163": f"AFS-W2-03-P30 {REC} section 6: Operator decision Q4 A; ADR-EBH-7-W1-PROD-DELTA-RUNTIME-TOOL-INVOKER-TENANT-GUARD.md (Accepted, retain) is the W1-PROD-ADR outcome; the guard at intergrax/runtime/nexus/tools/invoker.py:664,:681-702 is a mismatch guard and a blank or missing projected tenant is not refused (tests/unit/runtime/nexus/tools/test_runtime_tool_invoker_cross_tenant.py:48). Not a closure: reviewer needed.",
    "EDER-D-0660": f"AFS-W2-03-P30 {REC} section 7: Operator decision Q5 A (graceful drain commissioned); lane tests at the P28 head: xd_05 2 passed, rw_recovery 3 passed (EDER_P28_GATE_RUNS.txt). Not a closure: reviewer needed.",
    "EDER-F-0005": f"AFS-W2-03-P30 {REC} section 8: Operator decision Q8 A; the AST gates are canonical: scripts/maintenance/check_intergrax_no_applications_imports.py, check_agents_no_tier3_imports.py, check_closed_world_tier_gate.py, tests/unit/architecture/test_closed_world_tier_gate.py, test_bnd03_tier0_upward_edges_gate.py. Not a closure: reviewer needed.",
}

# needs_independent_audit: a fill is made only where the row's own subject decides it (re-judged per row, AFS-W2-03-P30 correction).
# Class ids are defined in the decision record, section "Audit-need classes". Every row of the 240 first-built "no" edits that is in
# none of these sets stays "tbd" with its AUDIT_NEED_UNDECIDED blocker.
AUDIT_CLASSES = {
    "Y1": "yes: the row's subject is an independent audit or its absence, an independent acceptance or certification claim, or a READY FOR AUDIT state; closure needs the independent G6 auditor",
    "Y2": "yes: proposed by the P28 package for a row whose closure needs an independent audit (P28 basis)",
    "N1": "no: the row is the register entry of a delegation or operator-decision record identifier; closing it links or names the record, with no audit, acceptance, certification or qualification claim",
    "N2": "no: the row states a plan, limit, ordering or authority boundary (not authorized, docs only, implementation not started) and makes no audit, acceptance, certification or qualification claim",
    "N3": "no: the row is a wording, citation or placeholder defect of a record with no audit, acceptance, certification or qualification claim",
}
AUDIT_YES = {
    f"EDER-D-{n}": "Y1"
    for n in (
        "0202 0203 0224 0257 0259 0262 0267 0277 0284 0288 0390 0400 0403 0417 0435 0455 0456 0457 0458 0514 0517 0524 0528 0532 0533 0548 0549 0551".split()
    )
}
AUDIT_NO: dict[str, str] = {f"EDER-D-{n:04d}": "N1" for n in range(597, 632)}
AUDIT_NO.update(
    {
        f"EDER-D-{n}": "N2"
        for n in "0182 0251 0258 0333 0335 0338 0343 0355 0415 0416 0420 0421 0422 0424 0425 0471".split()
    }
)
AUDIT_NO.update({f"EDER-D-{n}": "N3" for n in "0184 0233 0434 0446 0459 0596".split()})


def build(rows: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """(edits, dropped notes). Per row and field the highest proposed value wins; lowering is never built."""
    want: dict[tuple[str, str], tuple[str, str]] = {}
    for line in PROPOSED.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["kind"] == "row_edit":
            for e in rec["edits"]:
                if not e["conditional"]:
                    _keep(want, rec["reg_id"], e["field"], e["to"], e["basis"])
        elif rec["kind"] == "survivor_raise":
            basis = "raised so that the survivor carries at least the value of the rows to be superseded into it (P28 package, card C1)"
            _keep(want, rec["reg_id"], rec["field"], rec["to"], basis)
    edits: dict[str, dict[str, Any]] = {}
    dropped: list[str] = []
    for (rid, field), (to, basis) in sorted(want.items()):
        if field == "severity":
            # severity_source is an enum (AUDIT_FINDING, REGISTER_TOKEN, OWNER_RATED, NONE); no value is true for a rating
            # an agent makes, and the schema says the register never infers a severity: these go to the Operator PR.
            dropped.append(
                f"{rid} severity: {rows[rid][field]} -> {to} deferred to the Operator PR (no true severity_source)"
            )
            continue
        row = rows[rid]
        was = row[field]
        if RANK[field][to] <= RANK[field][was]:
            dropped.append(f"{rid} {field}: {was} already at or above {to}")
            continue
        if field == "needs_independent_audit":
            cls = AUDIT_YES.get(rid) or AUDIT_NO.get(rid)
            if cls is None and to == "yes":
                cls = "Y2"
            if cls is None:
                dropped.append(f"{rid} needs_independent_audit: stays tbd (not decided from the row's subject)")
                continue
            to = "yes" if cls.startswith("Y") else "no"
            if RANK[field][to] <= RANK[field][was]:
                dropped.append(f"{rid} {field}: {was} already at or above {to}")
                continue
            e = edits.setdefault(rid, {"base_sha256": row_hash(row), "group": GROUP, "reg_id": rid, "set": {}})
            e["set"][field] = to
            e["set"]["needs_independent_audit_reason"] = f"AFS-W2-03-P30 class {cls}: {AUDIT_CLASSES[cls]}"
            continue
        e = edits.setdefault(rid, {"base_sha256": row_hash(row), "group": GROUP, "reg_id": rid, "set": {}})
        e["set"][field] = to
    for rid, line in sorted(EVIDENCE.items()):
        row = rows[rid]
        e = edits.setdefault(rid, {"base_sha256": row_hash(row), "group": GROUP, "reg_id": rid, "set": {}})
        e["set"]["current_head_evidence"] = [*row["current_head_evidence"], line]
    return list(edits.values()), dropped


def _keep(want: dict[tuple[str, str], tuple[str, str]], rid: str, field: str, to: str, basis: str) -> None:
    cur = want.get((rid, field))
    if cur is None or RANK[field][to] > RANK[field][cur[0]]:
        want[(rid, field)] = (to, basis)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    lines = DEFAULT_REGISTER.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    edits, dropped = build(rows)
    print(f"{len(edits)} rows, {sum(len(e['set']) for e in edits)} fields; dropped {len(dropped)}")
    print("\n".join(dropped))
    if args.write:
        OUT.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in edits), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
