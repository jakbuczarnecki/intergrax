#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501

"""AFS-W2-03-P30 follow-up: build ``EDER_REGISTER_EDITS_AFS_W2_03_P30_FOLLOWUP.jsonl`` (evidence lines only).

Appends one evidence line to ``current_head_evidence`` of rows whose texts were corrected by PR 2014 (ed8793345) or
PR 2019 (f04eadebe) and of rows with a recorded run (``EDER_P30_FOLLOWUP_GATE_RUNS.txt``). No state, rating, criterion
or owner changes, and no line claims a review: no reader who is not the author has checked these texts. Rows that
PR 2020 (``af-w2-03-p30-operator-register``) edits are not touched; they are listed in ``SKIPPED_PR2020``.

Apply with ``apply_eder_agent_edits_p30.py --edits EDER_REGISTER_EDITS_AFS_W2_03_P30_FOLLOWUP.jsonl``.

Usage (repository root)::

    python <this file> [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apply_eder_agent_edits_p30 import DEFAULT_REGISTER, row_hash

HERE = Path(__file__).resolve().parent
OUT = HERE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_FOLLOWUP.jsonl"
GROUP = "AGENT_FOLLOWUP"
RUNS = "docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_P30_FOLLOWUP_GATE_RUNS.txt"
NOTE = "Evidence only; no reader who is not the author has checked it; the closure condition is not claimed met."
P14 = "PR 2014 (merge ed8793345)"
P19 = "PR 2019 (merge f04eadebe)"
EVIDENCE = {
    "EDER-D-0012": f"AFS-W2-03-P30 follow-up, {P14}: checklist FRZ-FRZ-13 and the closed-world gap register FIND-ACCEPTED-BASELINE now cite OD_ENT_01.json accepted_baseline_sha 480550d80b25; FRZ-FRZ-13 status stays OPEN. {NOTE}",
    "EDER-D-0011": f"AFS-W2-03-P30 follow-up, {P14}: gap register FIND-FORMAL-B6, checklist FRZ-EVOL/FRZ-AUD/FRZ-FRZ-11 and the roadmap residual-BLOCKER list now cite OD-EVOLX-B6-ACCEPT-2026-11-07 (b6_acceptance add6a6ce); the PENDING_FREEZE_AUDIT binding is unchanged. {NOTE}",
    "EDER-F-0086": f"AFS-W2-03-P30 follow-up, {P14}: checklist EVOL rows 1..10 now carry the EVOL-X IIAC audit PASS SHAs (TES 3c4a641b, audit SHA bbf3e33b). {NOTE}",
    "EDER-F-0109": f"AFS-W2-03-P30 follow-up, {P14}: checklist AUD-06 and the EVOL rows carry the audit verdict table SHAs. {NOTE}",
    "EDER-F-0139": f"AFS-W2-03-P30 follow-up, {P14}: architecture/MEMORY_ARCHITECTURE.md corrected to memory_provider_admission.py L428 and L741. Documentation only; negative tests and audit were not part of that PR. {NOTE}",
    "EDER-F-0057": f"AFS-W2-03-P30 follow-up, {P14}: the roadmap TOOL-LIFE-X ledger row now states that f5c9330973 is dated 2026-10-23, touches one pre-audit file and is an ancestor of 45b8f9699. {NOTE}",
    "EDER-F-0010": f"AFS-W2-03-P30 follow-up, {P14}: limit text lowered by annotation in the roadmap and the FRZ matrix; no status change. {NOTE}",
    "EDER-F-0030": f"AFS-W2-03-P30 follow-up, {P14}: limit text lowered by annotation in the roadmap and the FRZ matrix; no status change. {NOTE}",
    "EDER-F-0044": f"AFS-W2-03-P30 follow-up, {P14}: limit text lowered by annotation in the roadmap and the FRZ matrix; no status change. {NOTE}",
    "EDER-F-0085": f"AFS-W2-03-P30 follow-up, {P14}: limit text lowered by annotation in the roadmap and the FRZ matrix; no status change. {NOTE}",
    "EDER-F-0015": f"AFS-W2-03-P30 follow-up, {P19}: a note in roadmap section 5 labels the ledger-only stage IDs by parent stage; the closure text stays the original limitation record. {NOTE}",
    "EDER-F-0234": f"AFS-W2-03-P30 follow-up, {P19}: architecture and plan SCENARIO_FACTORY and MCP_SERVER point to the roadmap row and PR 507 merge SHA; the ADR status Proposed is annotated. {NOTE}",
    "EDER-F-0048": f"AFS-W2-03-P30 follow-up, {P19}: historical text in the roadmap stage index, ledger row and SFX_INDEX annotated with SFX_PRE_FREEZE_DOCS_CLOSED. {NOTE}",
    "EDER-F-0089": f"AFS-W2-03-P30 follow-up, {P19}: FRZ checklist CTR-02 and CTR-06 now carry the full EBH-5 and EBH-6 SHAs and records; the EBH-6 auditor identity is not evidenced. {NOTE}",
    "EDER-F-0095": f"AFS-W2-03-P30 follow-up, {P19}: FRZ matrix and checklist replace GOV-X* by GOV-X1 and GOV-X2; the TRC narrative is marked historical. {NOTE}",
    "EDER-F-0130": f"AFS-W2-03-P30 follow-up, {P19}: MCP_SERVER architecture ADR status annotated; headers already state the closed status. {NOTE}",
    "EDER-F-0098": "AFS-W2-03-P30 follow-up: PR 2017 (merge 00b43ddbc1390416b78ff7422687e2c31ae8fa77) added STATE-X citation gate tests for the original FRZ-REC-09 test_sxf_q21 case. Evidence only; the row stays open because needs_independent_audit is yes and no independent audit artefact exists.",
    "EDER-D-0070": f"AFS-W2-03-P30 follow-up run ({RUNS}): tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py, 7 passed at ab491682cee44ac2c15e5ef136e23673e496020f (PYTHONPATH=. uv run --frozen pytest, rc 0). Evidence only: the Operator ruling OD-HIST03-B is not recorded and the row needs an independent audit (HIGH).",
    "EDER-D-0740": f"AFS-W2-03-P30 follow-up run ({RUNS}): 8 STATE-X test files that changed after baseline bd54941d9 or use changed support modules, 249 passed and 1 skipped at ab491682cee44ac2c15e5ef136e23673e496020f (the skip: baseline worktree 4ed4c01d3 not present). Evidence only: not the whole stage suite (a whole-layer run is refused outside Operator mode) and the log is not linked from the roadmap row.",
    "EDER-D-0742": f"AFS-W2-03-P30 follow-up run ({RUNS}): the same 8 STATE-X test files, 249 passed and 1 skipped at ab491682cee44ac2c15e5ef136e23673e496020f. Evidence only: no delta audit or re-acceptance at an exact SHA exists and the roadmap row does not restrict its claim to the certified SHA.",
}
SKIPPED_PR2020 = (
    "D-0403 D-0408 D-0077 D-0081 D-0240 D-0234 D-0524 D-0528 D-0532 D-0206 D-0236 D-0459 "
    "F-0120 F-0143 F-0187 F-0189 F-0193 F-0194"
).split()


def build(rows: dict[str, dict]) -> list[dict]:
    edits = []
    for rid, line in sorted(EVIDENCE.items()):
        row = rows[rid]
        edits.append(
            {
                "base_sha256": row_hash(row),
                "group": GROUP,
                "reg_id": rid,
                "set": {"current_head_evidence": [*row["current_head_evidence"], line]},
            }
        )
    return edits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    lines = DEFAULT_REGISTER.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    edits = build(rows)
    print(f"{len(edits)} rows")
    if args.write:
        OUT.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in edits), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
