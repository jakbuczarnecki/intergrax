#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501

"""AFS-W7-10: build the register edits and the partial-inventory edits of the EDER settlement at the M3^5 candidate.

Writes ``EDER_REGISTER_EDITS_AFS_W7_10.jsonl`` (one ``{base_sha256, group, reg_id, set}`` line per closed row, the format
of ``apply_eder_agent_edits_p30.py``) and ``EDER_PARTIAL_INVENTORY_EDITS_AFS_W7_10.jsonl``. Only rows whose closing
evidence is in the repository at the base SHA are closed. Acceptance, deferral and withdrawal are Operator acts and are
not written here. Apply with ``apply_eder_settlement_w7_10.py``.

Usage (repository root)::

    python <this file>
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
QUAL = "docs/project/maintainers/qualification"
REGISTER = ROOT / QUAL / "enterprise_debt_register/register.jsonl"
BASE_SHA = "112a1eb9f4ca1ddab5e39f05280770dfce8f073a"
W = f"{QUAL}/arch_freeze_program"
RECORD = f"{W}/eder_triage/EDER_SETTLEMENT_RECORD_AFS_W7_10.md"
TABLE = f"{W}/w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md"
OD14 = f"{W}/operator_decisions/OD-AF-14-M3-2026-12-18.md"
OD14A = f"{W}/operator_decisions/OD-AF-14A-M3PRIME-2026-12-18.md"
OD26 = f"{W}/operator_decisions/OD-AF-26-W7-04-VBN-RULINGS-2026-12-19.md"
V03 = f"{W}/w6_audits/AFS_W6_03_INDEPENDENT_VERDICT.md"
V05 = f"{W}/w6_audits/AFS_W6_05_INDEPENDENT_VERDICT.md"
V06 = f"{W}/w6_audits/AFS_W6_06_INDEPENDENT_VERDICT.md"
V08 = f"{W}/w6_audits/AFS_W6_08_INDEPENDENT_VERDICT.md"
W704 = f"{W}/w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD.md"
W704V = f"{W}/w7_records/AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT.md"
PDC_AUDIT = f"{QUAL}/platform_domain_completeness/PDC_INDEPENDENT_AUDIT.md"
CLOSED_BY = (
    "AFS-W7-10 settlement (session local_c5060c4a-b621-4b84-8571-5809de57e900): evidence read at "
    f"{BASE_SHA}; record {RECORD}"
)
REVIEWED_BY = (
    "Independent review-run of the AFS-W7-10 pull request (a session that is not the author); the cited verdict "
    "records were produced by auditor sessions distinct from the producers of the evidence"
)
AUDITOR = "local_11da1461-1388-444e-977b-5f04f703d652"

SPEC: dict[str, tuple[str, list[str]]] = {
    "EDER-F-0025": (
        f"{TABLE} row 2 (TOOL-LIFE-X: CLOSED, independent verdict {V03} with Addendum A1, auditor {AUDITOR} distinct from planner, executor, implementers and signers; initial CONDITIONAL, CLOSED after F-03, F-04, C-4); independence basis R-W6-03-F03 extended by {OD14} point 3; M3 confirmed by {OD14}, re-bound to M3' by {OD14A}",
        [V03, TABLE],
    ),
    "EDER-F-0033": (
        f"Same subject as EDER-F-0025. {TABLE} row 2 (TOOL-LIFE-X CLOSED) with the independent verdict {V03} and Addendum A1: the CONDITIONAL/STOP audit named by the row was superseded by that verdict; independence basis R-W6-03-F03 ({OD14} point 3)",
        [V03, TABLE],
    ),
    "EDER-F-0047": (
        f"{TABLE} row 10 (PDC-X: CLOSED scoped; global audit {PDC_AUDIT} line 12 PASS_SCOPED by a new clean session, T-IGX-041-P delta covered by {QUAL}/AFS_W6_07_FAMILY_SUITES_COVERAGE_RECORD.md line 43); independence basis {OD14} point 3. The baseline state named by the row (PDC-X open, P8 audit PARTIAL, no P9) no longer holds",
        [PDC_AUDIT, TABLE],
    ),
    "EDER-F-0050": (
        f"TRACE-X independent re-run: {V05} (auditor {AUDITOR}, not the executor; TRACE-X PASS 743 passed, 0 failed, 0 skipped at audit pin 5cc82183b07753e8a8d082584b96e639dfe11034). This is the independent audit artefact and independence basis the row asks for; precedent for closing on this verdict: EDER-D-0742. The register closure condition names AFS-W6-13, whose table ({TABLE}) does not list TRACE-X; the closure here rests on the W6-05 verdict",
        [V05],
    ),
    "EDER-F-0064": (
        f"{TABLE} row 9 (MCP-SERVER-X CLOSED scoped) and {V06} line 12: delta eadb1c21..G2 PASS (183 passed), the delta up to b0e19bf61 covered by an independent MCP-RC re-audit PASS_SCOPED, later changes mapped to recorded corrections (27 passed); independence basis {OD14} point 3",
        [V06, TABLE],
    ),
    "EDER-D-0226": (
        f"{TABLE} row 8 (ENT-AUDIT-X: CLOSED by Operator waiver of the HIST-85 bar, which stands as FAIL 25/34) with the independent verdict {V08} (auditor {AUDITOR}, mechanical half green 31/31, 0 findings). The table records the ENT-AUDIT-X residual with an independent verdict as the closure condition requires; the closure is by waiver, not by a pass of the HIST-85 sample",
        [V08, TABLE],
    ),
    "EDER-D-0262": (
        f"{TABLE} summary line 'CLOSED 10/10': all ten pre-ENT predecessors carry an independent exact-SHA verdict reference (SKILL-X, TOOL-LIFE-X, DIST-SCALE-X, DUP-X, EBH-7, ROADMAP-REPLAY-X, EVOL-X, ENT-AUDIT-X, MCP-SERVER-X, PDC-X); independence basis R-W6-03-F03 extended by {OD14} point 3. The row's own condition is W6-13 verifying predecessor closure 10/10. The EXACT_BLOCKER rows EDER-D-0261, D-0264, D-0592 and D-0595 are not closed by this evidence",
        [TABLE],
    ),
    "EDER-D-0177": (
        f"{W704}: PT-VBN VERDICT 7/7 PASS at M3' 4ca3faaa6c935424ecfb4ac027ae6222317cb412 (VBN 2.1-2.7 including the SQLite annex), independent re-audit {W704V}, Operator rulings {OD26}. FIND-FORMAL-B6 and FIND-ACCEPTED-BASELINE are confirmed superseded as the row's own closure condition states",
        [W704V, W704],
    ),
    "EDER-D-0436": (
        f"Same VBN blockers as EDER-D-0177: {W704} 7/7 PASS (independent re-audit {W704V}, auditor distinct from ECAP-2C, PT-Q02 and W8), Operator rulings {OD26}; FIND-FORMAL-B6 and FIND-ACCEPTED-BASELINE superseded per the EDER-D-0177 closure condition",
        [W704V, W704],
    ),
}


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def main() -> None:
    rows = {
        json.loads(x)["reg_id"]: json.loads(x) for x in REGISTER.read_text(encoding="utf-8").split("\n") if x.strip()
    }
    edits, inv = [], []
    for rid, (evidence, audit_refs) in SPEC.items():
        row = rows[rid]
        setv: dict[str, Any] = {
            "lifecycle_state": "CLOSED",
            "disposition": "CLOSED_VERIFIED",
            "closure_evidence": evidence,
            "closed_at_sha": BASE_SHA,
            "closed_by": CLOSED_BY,
            "reviewed_by": REVIEWED_BY,
        }
        if row.get("needs_independent_audit") == "yes":
            setv["independent_audit_ref"] = "; ".join(audit_refs) + f"@{BASE_SHA}"
        edits.append({"base_sha256": row_hash(row), "group": "AFS_W7_10_CLOSED", "reg_id": rid, "set": setv})
        inv.append(
            {
                "reg_id": rid,
                "partial": False,
                "basis": f"AFS-W7-10 settlement at {BASE_SHA}: the closing evidence the row was bound to is in the repository ({audit_refs[0]}); row closed, see {RECORD}",
            }
        )
    (HERE / "EDER_REGISTER_EDITS_AFS_W7_10.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in edits), encoding="utf-8", newline="\n"
    )
    (HERE / "EDER_PARTIAL_INVENTORY_EDITS_AFS_W7_10.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in inv), encoding="utf-8", newline="\n"
    )
    print(f"{len(edits)} register edits, {len(inv)} inventory edits")


if __name__ == "__main__":
    main()
