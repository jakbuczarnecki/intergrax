# ruff: noqa: E501
"""Build the ECS-S5-27 Campaign B closure accounting from committed inputs only.

No decision and no verdict is made here. The builder reads the committed dossiers of ECS-S5-02..26 and the
committed independent verdicts, checks every cited anchor, and writes three files next to this script:
CAMPAIGN_B_CLOSURE.jsonl, CAMPAIGN_B_CLOSURE_SUMMARY.json, CAMPAIGN_B_CLOSURE_RECORD.md.

Run from the repository root:
  uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27/build_campaign_b_closure.py
  ... --check   rebuild in memory and compare with the committed files (exit 1 on any difference)

The 51 finding ids come from the routing table of the delivery specification (Appendix A.5), not from the
per-item records, and every id must also exist in the master finding matrix. A missing id, a duplicate id
or an id outside the set stops the build.
"""

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
CAMPAIGN = "docs/project/maintainers/qualification/enterprise_campaign"
SPEC = "docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md"
MATRIX = "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl"
EQO_RUNS = "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs"
HERE = Path(__file__).resolve().parent
OUT_JSONL = HERE / "CAMPAIGN_B_CLOSURE.jsonl"
OUT_SUMMARY = HERE / "CAMPAIGN_B_CLOSURE_SUMMARY.json"
OUT_RECORD = HERE / "CAMPAIGN_B_CLOSURE_RECORD.md"

# Spec section 1.8 dispositions. An exact blocker is not a disposition; it is a recorded statement.
DISPOSITIONS = (
    "DELIVERED_FIX",
    "COMPLETED_REQUALIFICATION",
    "SETTLING_OWNER_DECISION",
    "JUSTIFIED_NO_ACTION",
    "OPERATOR_ACCEPTED_LIMITATION",
)
STATES = ("CLOSED", "CLOSED_WITH_RESIDUAL_BLOCKERS", "EXACT_BLOCKER", "OPEN")
BLOCKER_FIELDS = ("owner", "required_input", "revision", "unblock_route", "consuming_item")
S7_07 = "ECS-S7-07"
S6_01 = "ECS-S6-01"

W2_ITEMS = tuple(f"ECS-S5-{n:02d}" for n in range(2, 15))
WB_ITEMS = tuple(f"ECS-S5-{n}" for n in range(15, 27))

# area: wb, item, dir, disposition+COR evidence files, verdict file, overall verdict anchor, full run revision, verdict-section label
AREAS = {
    "WB01": (
        "ECS-S5-15",
        "DIS_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "PASS_SCOPED",
        "2409bd441f293d7c7a40f5885a7aee43c1597e66",
    ),
    "WB02": (
        "ECS-S5-16",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED",
        "0878776defd7ff8bb9ac7a89efa03333b1e66db9",
    ),
    "WB03": (
        "ECS-S5-17",
        "DISPOSITION.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "2756394d326a7ddc61a7033ab842d0dffa38a94c",
    ),
    "WB04": (
        "ECS-S5-18",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "4148f6b699de83fd2969cce46a72de814e1d4a7c",
    ),
    "WB05": (
        "ECS-S5-19",
        "DIS_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "8151506f650e3488a08d9a7ffbac46564ed23b4e",
    ),
    "WB06": (
        "ECS-S5-20",
        "DISPOSITIONS.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "c9dfa5b8099f029438244fe2e5e69f3c5896cb70",
    ),
    "WB07": (
        "ECS-S5-21",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "PASS_WITH_CORRECTIONS",
        "dda5f69752ca5635196ef65af27f6ad9818473b9",
    ),
    "WB08": (
        "ECS-S5-22",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "304ed8bb2d6249375f4818154d8a60c694e5df06",
    ),
    "WB09": (
        "ECS-S5-23",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "1759368be150cd02867eb84b93bdef625a204b19",
    ),
    "WB10": (
        "ECS-S5-24",
        "DISPOSITION_RECORD.md",
        "INDEPENDENT_VERDICT_2.md",
        "PASS",
        "ef52f7d1c92cf740d5d8ad9b54f8b019bdb82bb3",
    ),
    "WB11": (
        "ECS-S5-25",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "ce8b857c1bcb4c6f4ed43af91a2ef53eb8cfd97d",
    ),
    "WB12": (
        "ECS-S5-26",
        "DISPOSITION_RECORD.md",
        "V_AUD_INDEPENDENT_VERIFICATION.md",
        "CONFIRMED_SCOPED",
        "48aaf49c113a80c5b688aac13507859d0c13ed96",
    ),
}
# Older W3 verdict files of the same area (kept visible as history; they pre-date the Campaign B re-run).
HISTORICAL_W3 = {wb: f"{EQO_RUNS}/{wb.lower()}/AUD_SESSION_E.md" for wb in AREAS}
HISTORICAL_EXTRA = {
    "WB10": [
        (
            "INDEPENDENT_VERDICT.md",
            "FAIL for EQOA-A2-030 (clause 3); PASS with notes for EQOA-A2-019 and EQOA-A5-012; bound to run revision 4ea7721803ba47c927522569c79e38ebfbc223de; findings F1-F3 and notes N1-N3 were resolved in INDEPENDENT_VERDICT_2.md",
        )
    ],
    "WB01": [
        (
            "COR_DRV_CLS_RECORD.md",
            "the historical area verdict FAIL is preserved: the P00 run does not close any finding",
        )
    ],
}


# finding id -> (wb, state, disposition, source label, summary, covers, blocker(owner,input,unblock,consuming)|None, residual note, split)
def _b(owner, inp, unblock, consuming=S7_07):
    return {"owner": owner, "required_input": inp, "unblock_route": unblock, "consuming_item": consuming}


CAMPAIGN_ELSEWHERE = "ECS-S5-34"
F = {}


def add(fid, wb, state, disp, label, summary, covers, blocker=None, residual="", split="campaign_b"):
    F[fid] = {
        "wb": wb,
        "state": state,
        "disposition": disp,
        "source_label": label,
        "summary": summary,
        "verdict_covers_disposition": covers,
        "blocker": blocker,
        "residual": residual,
        "split": split,
    }


# WB01
add(
    "EQOA-A4-044",
    "WB01",
    "CLOSED",
    "DELIVERED_FIX",
    "CORRECTED_VERIFIED",
    "Fix 8d4b5b37f; negative tests NT-FC1-01 and NT-FC1-04 proven by mutation.",
    True,
)
add(
    "EQOA-A5-003",
    "WB01",
    "CLOSED",
    "JUSTIFIED_NO_ACTION",
    "REFUTED_NO_WEAKENING",
    "Refuted: no weakening shown; the earlier blocker is cleared.",
    True,
)
add(
    "EQOA-A4-015",
    "WB01",
    "EXACT_BLOCKER",
    None,
    "CLASSIFIED_PARTIAL",
    "46 hits classified, 14 production-reachable with the posture not propagated. The classification was written after the audit, so the narrowed claim is not independently verified.",
    False,
    _b(
        "Execution Engine owner",
        "Per hit (14 class-R rows): the owner decision to propagate the posture (product correction with a negative test) or to accept a documented non-strict path with the contract text; plus a production-mode NexusLoop behavioural probe. Governance owner decides rows 8 and 46 (persistence posture); the Execution Engine owner is the single accountable owner.",
        "Owner decision per row, then a delivered fix or a recorded justification; the probe is run at the joint revision.",
        S7_07,
    ),
)
add(
    "EQOA-A1-021",
    "WB01",
    "EXACT_BLOCKER",
    None,
    "BLOCKED_EXACT",
    "No audit record for commit 324ad07d6 and no relabel by the owner (EDER-F-0029).",
    True,
    _b(
        "ARCH-FREEZE program owner",
        "An audit record for commit 324ad07d6, or the owner's relabel of the claim (EDER-F-0029).",
        "The owner files the record or the relabel; an independent verdict then binds it.",
        S7_07,
    ),
)
add(
    "EQOA-A7-030",
    "WB01",
    "EXACT_BLOCKER",
    None,
    "PARTIALLY_CLOSED",
    "SSOT-D2 is closed (audited in ECS-S4-02/AUDIT_REPORT.md). DS-3, SSOT-D3, F-03 and F-04 stay open.",
    True,
    _b(
        "Operator",
        "DS-3: a post-correction SHA, the Operator go for AR-54/PT-Q08 and a fresh auditor. SSOT-D3: Operator decision (PROD-Q / TOOL-LIFE-X owner). F-03 and F-04: SKILL-X owner; plan text by the Operator.",
        "Operator decisions and the independent TOOL-LIFE-X and SKILL-X reviews of ECS-S5-34.",
        S7_07,
    ),
    "Settled by Campaign B: SSOT-D2 only. Owned by ECS-S5-34 and the TOOL-LIFE-X / SKILL-X owners: DS-3, SSOT-D3, F-03, F-04.",
    "split",
)
# WB02
add(
    "EQOA-A4-006",
    "WB02",
    "CLOSED",
    "JUSTIFIED_NO_ACTION",
    "EVIDENCED_NO_DEFECT",
    "Evidenced no defect; verdict CONFIRMED.",
    True,
)
add(
    "EQOA-A4-027",
    "WB02",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "Five sites use tenant_id 'lab' (listed in the COR table).",
    True,
    _b(
        "TENANT-X owner",
        "Owner decision per site: keep as lab-only or replace by a bound tenant (reserved Operator-level decision via PROD-Q).",
        "Owner decision, then a delivered fix with a negative test or a recorded justification.",
    ),
)
add(
    "EQOA-A7-009",
    "WB02",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "No replayed E2E and no Operator disposition.",
    True,
    _b(
        "Tenant platform owner",
        "A replayed end-to-end proof or an Operator disposition.",
        "Run the replay at the joint revision or record the Operator disposition.",
        S6_01,
    ),
)
add(
    "EQOA-A7-028",
    "WB02",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "EBH-7 decision and architectural reconciliation missing.",
    True,
    _b(
        "EBH-7 owner",
        "The Operator EBH-7 decision plus the architectural reconciliation.",
        "Operator decision, then the reconciliation record.",
    ),
)
add(
    "EQOA-A7-031",
    "WB02",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "Routed-proof replay or an Operator EBH-7 disposition missing.",
    True,
    _b(
        "EBH-7 owner",
        "A routed-proof replay or an Operator EBH-7 disposition.",
        "Replay at the joint revision or Operator disposition.",
        S6_01,
    ),
)
add(
    "EQOA-A8-006",
    "WB02",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "No tenant/security rule section or pointer per hub.",
    True,
    _b(
        "PROD-Q domain owners",
        "A tenant and security rule section, or a pointer to one, in each hub document.",
        "Domain owners add the sections; an independent check binds them.",
    ),
)
# WB03
add(
    "EQOA-A4-026",
    "WB03",
    "CLOSED",
    "DELIVERED_FIX",
    "ALREADY_CORRECTED_VERIFIED",
    "P1 oracle met: 22 passed; verifier factory rejects unset or unknown mode.",
    True,
)
add("EQOA-A4-037", "WB03", "CLOSED", "DELIVERED_FIX", "ALREADY_CORRECTED_VERIFIED", "P3 oracle met: 31 passed.", True)
add(
    "EQOA-A3-027",
    "WB03",
    "CLOSED",
    "DELIVERED_FIX",
    "ALREADY_CORRECTED_VERIFIED",
    "P4 oracle met: 9 passed; store-precedence pinning confirmed.",
    True,
)
add(
    "EQOA-A4-031",
    "WB03",
    "EXACT_BLOCKER",
    None,
    "BLOCKED_EXACT",
    "P2A line 373 has a conditional skip with no fail-closed branch (gap class G-DEC).",
    True,
    _b("Operator", "Decision OD-031.", "Operator decision OD-031, then a fix or justification with a negative test."),
)
# WB04
add(
    "EQOA-A2-047",
    "WB04",
    "CLOSED_WITH_RESIDUAL_BLOCKERS",
    "JUSTIFIED_NO_ACTION",
    "REFUTED_AT_REVISION",
    "Refuted at the run revision (probe X1: 46 passed, 15 node ids present). Two record-edit blockers remain.",
    True,
    _b(
        "QUAL-X owner",
        "Blocker 1: the stale assertion in tests/qualification/control_planes/ctrl_x/test_ctrl_x_r2_security_baseline.py must be corrected. Blocker 2 (owner ARCH-FREEZE): FRZ-CTL-01 wording in ARCH-FREEZE-owned records.",
        "Owners edit the assertion and the wording; an independent check binds them.",
    ),
    "Two residual record-edit blockers; the primary owner is QUAL-X, the second part belongs to the ARCH-FREEZE owner.",
)
add(
    "EQOA-A7-013",
    "WB04",
    "EXACT_BLOCKER",
    None,
    "EXECUTION_HALF_CLOSED",
    "42 passed (execution half closed); the ownership close or reword is open.",
    True,
    _b(
        "PDC-X owner (D6)",
        "Ownership close or reword plus the impact statement for FRZ-SEC-04 and FRZ-TEN-11 (EDER-F-0192, EDER-D-0111); Operator decision.",
        "Operator decision and the owner record.",
    ),
)
add(
    "EQOA-A5-015",
    "WB04",
    "EXACT_BLOCKER",
    None,
    "BLOCKED_EXACT",
    "Blocker upheld by the verdict.",
    True,
    _b(
        "ARCH-FREEZE owner",
        "An Operator-mode FULL ENT-AUDIT run pinned to a freeze-candidate SHA (the Operator starts it).",
        "Operator starts the full run on the freeze-candidate SHA.",
        S6_01,
    ),
)
# WB05
add(
    "EQOA-A2-009",
    "WB05",
    "CLOSED",
    "DELIVERED_FIX",
    "ALREADY_CORRECTED_VERIFIED",
    "Already corrected and verified; seeded negative test exists.",
    True,
)
add(
    "EQOA-A3-011",
    "WB05",
    "CLOSED",
    "DELIVERED_FIX",
    "ALREADY_CORRECTED_VERIFIED",
    "Already corrected and verified; the proof is a real-tree AST gate only, no seeded negative.",
    True,
    residual="No seeded negative control for this row.",
)
add(
    "EQOA-A7-021",
    "WB05",
    "CLOSED",
    "DELIVERED_FIX",
    "ALREADY_CORRECTED_VERIFIED / NOT_REPRODUCIBLE_AT_REVISION",
    "Already corrected and verified; seeded negatives exist.",
    True,
)
add(
    "EQOA-A4-007",
    "WB05",
    "CLOSED_WITH_RESIDUAL_BLOCKERS",
    "COMPLETED_REQUALIFICATION",
    "CLOSED_SCOPED",
    "Closed as scoped; seeded negatives exist. A residual is routed as the new candidate ECS-S5-19-C01.",
    True,
    _b(
        "Operator",
        "Security decision on candidate ECS-S5-19-C01 (intergrax/runtime/execution/context_engine_resolver.py:29 importlib.import_module without a guard): option 1 a guard, option 2 an accepted-risk record.",
        "Operator decision between the two options.",
    ),
    "ECS-S5-19-C01 is not one of the 51 findings; it is reported separately.",
)
add(
    "EQOA-A4-020",
    "WB05",
    "EXACT_BLOCKER",
    None,
    "CLOSED_SCOPED_OWNER_RATIFIED",
    "The closed list is an owner ratification with no seeded negative control; whether that is acceptable is an owner decision that is not taken.",
    True,
    _b(
        "Integrations owner (EBH-2F)",
        "The owner decision that the ratified closed list is acceptable, or a seeded negative control.",
        "Owner decision or a negative test.",
    ),
)
# WB06
add(
    "EQOA-A4-025",
    "WB06",
    "CLOSED_WITH_RESIDUAL_BLOCKERS",
    "COMPLETED_REQUALIFICATION",
    "CLOSED_SCOPED",
    "Gate P1 (118 passed) classifies ambient env reads under intergrax/runtime; it records sites, it does not remove them.",
    True,
    _b(
        "Operator",
        "Assign an owner (CONFIG-X owner proposed) and decide whether classification without removal is acceptable for the other tiers.",
        "Operator assigns the owner and decides.",
    ),
)
add(
    "EQOA-A4-042",
    "WB06",
    "CLOSED_WITH_RESIDUAL_BLOCKERS",
    "COMPLETED_REQUALIFICATION",
    "CLOSED_SCOPED",
    "Neutral global-settings defaults proven by one test. An override test and a doc correction were added at COR, after the verdict.",
    True,
    _b(
        "Operator",
        "Assign a package owner for intergrax/globals; the CONFIG-X owner documents the .env.example values.",
        "Operator assigns the owner.",
    ),
)
add(
    "EQOA-A5-002",
    "WB06",
    "CLOSED",
    "COMPLETED_REQUALIFICATION",
    "CLOSED_GUARD_ROUTING",
    "P3b: 38 passed, 0 skipped with the extras. The separate residual N-D3-1 is not a defect of A5-002.",
    True,
    residual="N-D3-1 (LLM adapters owner, Operator assigns) is a separate claim, not part of this finding.",
)
# WB07
add(
    "EQOA-A2-043",
    "WB07",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "Evidence gap: certified surfaces changed after closure without requalification (27 commits since baseline 258bbf6a).",
    True,
    _b(
        "HARNESS-W4 owner",
        "The certified closure SHA per surface plus an independent requalification record.",
        "Requalification by an independent verifier at the joint revision.",
        S6_01,
    ),
)
add(
    "EQOA-A2-049",
    "WB07",
    "CLOSED",
    "JUSTIFIED_NO_ACTION",
    "REFUTED_AT_REV",
    "Refuted: all six directory prefixes classify an uninventoried module as G_UNCLEAR. A residual was fixed in tests with a negative test at COR.",
    True,
)
add(
    "EQOA-A4-034",
    "WB07",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "No owner sentence for the retry budget (reserved design decision).",
    True,
    _b(
        "HARNESS-W4 owner",
        "One owner sentence on the retry-budget owner (PROD-Q), a reserved design decision.",
        "Owner decision.",
    ),
)
add(
    "EQOA-A4-045",
    "WB07",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "12 unmapped classes lack a mapping table.",
    True,
    _b(
        "PDC-X owner (D8 artifact reference)",
        "A mapping table for the 12 unmapped classes.",
        "Owner delivers the table; an independent check binds it.",
    ),
)
# WB09
add(
    "EQOA-A2-027",
    "WB09",
    "OPEN",
    "DELIVERED_FIX",
    "CORRECTED_DOC_DRIFT",
    "Roadmap lines 537 and 2204 were edited at COR, after the verdict. The verdict confirmed the finding as scoped and does not cover the correction.",
    False,
    _b(
        "SKILL-X acceptance owner",
        "An independent check of the corrected roadmap lines, and the independent requalification of the old-SHA SKILL-X acceptance.",
        "Independent check of the correction; requalification via ECS-S5-34 B2/B3.",
        S7_07,
    ),
    "Settled by Campaign B: nothing independently verified. Owned by ECS-S5-34: the SKILL-X requalification.",
    "split",
)
add(
    "EQOA-A4-040",
    "WB09",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "Governed by DP-19 (APPLICATION_HOSTING.md:585) plus the G-01 ceiling gate; the A4-040 result is missing. It does not gate S5 or S6.",
    True,
    _b(
        "Operator",
        "Operator decision D-3 (the A4-040 result, X-5), delivered by the ARCH-FREEZE owner.",
        "Operator decision D-3.",
    ),
)
# WB10
add(
    "EQOA-A2-019",
    "WB10",
    "CLOSED",
    "COMPLETED_REQUALIFICATION",
    "CONFIRMED_TEST_DEFECT_CORRECTED",
    "Test-side classification defect corrected (#1659, 609ff979b) and requalified; verdicts 1 and 2 PASS.",
    True,
    residual="The claim 'pass at the final candidate state' is left to ECS-S6-01 and ECS-S7-*.",
)
add(
    "EQOA-A5-012",
    "WB10",
    "CLOSED",
    "COMPLETED_REQUALIFICATION",
    "REFUTED_AT_REV",
    "Requalification completed; verdicts 1 and 2 PASS.",
    True,
)
add(
    "EQOA-A2-030",
    "WB10",
    "EXACT_BLOCKER",
    None,
    "EXACT_BLOCKER",
    "Part (a) is closed; parts (b), (c) and (d) are exact blockers (see the parts table). The S5-24 files are unchanged; this is a consolidation to one owner and one consuming item per part.",
    True,
    _b("Operator", "See parts (b), (c), (d).", "See parts (b), (c), (d).", S7_07),
)
# WB11
add(
    "EQOA-A6-007",
    "WB11",
    "CLOSED",
    "JUSTIFIED_NO_ACTION",
    "REFUTED",
    "Refuted, scoped to intergrax/ and agents/; negative tests added at COR for the probe defect.",
    True,
)
add(
    "EQOA-A2-024",
    "WB11",
    "CLOSED",
    "JUSTIFIED_NO_ACTION",
    "REFUTED",
    "Refuted at ce8b857c1 and re-confirmed at the DRV head (2 platform skips).",
    True,
)
add(
    "EQOA-A7-037",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "Skip-register gap.",
    True,
    _b(
        "EBH-7 skip-register owner",
        "The skip register entry or decision for the open skips.",
        "Owner files the register entry; an independent check binds it.",
    ),
)
add(
    "EQOA-A1-008",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "Acceptance-matrix gap.",
    True,
    _b(
        "ARCH-FREEZE acceptance-matrix owner",
        "The acceptance-matrix correction or owner decision.",
        "Owner edit plus an independent check.",
    ),
)
add(
    "EQOA-A1-012",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "ACCEPTED_SCOPED_LIMITATION (label only)",
    "The COR label ACCEPTED_SCOPED_LIMITATION has no recorded Operator D-2 decision, so by rule the row is an exact blocker owned by the Operator.",
    True,
    _b("Operator", "A D-2 decision accepting the limitation, or a fix.", "Operator records decision D-2."),
)
add(
    "EQOA-A1-015",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "The count 438 is not reproduced.",
    True,
    _b(
        "PROD-Q stage owner",
        "A reproduced count or a corrected claim.",
        "Owner reproduces or corrects; an independent check binds it.",
        S6_01,
    ),
)
add(
    "EQOA-A2-023",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "The independent replay was supplied by the audit; the closure-record audit and the full P0 scope are open.",
    True,
    _b(
        "PROD-Q stage owner",
        "A closure-record audit and the full P0 scope run; the Operator designates the reviewer.",
        "Reviewer designated by the Operator.",
        S6_01,
    ),
)
add(
    "EQOA-A2-051",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "RED_BASIS_UNRECORDED_GREEN_AT_REV",
    "Green at the revision, but the red basis is unrecorded (EDER-F-0080).",
    True,
    _b(
        "QUAL-X owner",
        "The original selection command and a per-failure mapping of the 47 failures. The known-red register belongs to ECS-S5-38.",
        "Owner supplies the command and mapping; register items settle in ECS-S5-38.",
        S7_07,
    ),
)
add(
    "EQOA-A7-003",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED",
    "No closed-world inventory for DG-001, DG-002, OPEN-BP-01.",
    True,
    _b(
        "ARCH-FREEZE owner",
        "A closed-world inventory for DG-001, DG-002 and OPEN-BP-01.",
        "Owner delivers the inventory; an independent check binds it.",
    ),
)
add(
    "EQOA-A7-007",
    "WB11",
    "EXACT_BLOCKER",
    None,
    "CONFIRMED_SCOPED",
    "Hardcoding and DUP-X register gap.",
    True,
    _b(
        "EBH-6 hardcoding owner",
        "The owner decision on the hardcoding list; the DUP-X register owner supplies the register entry.",
        "Owners file the decision and the register entry.",
    ),
)
# WB12
add(
    "EQOA-A3-019",
    "WB12",
    "EXACT_BLOCKER",
    None,
    "OPEN_EVIDENCE_GAP",
    "47 PASS rows: 19 have no bound SHA, 28 have a bound SHA with product commits since it. No row is shown wrong; none is shown current.",
    True,
    _b(
        "ARCH-FREEZE evidence reconciliation owner",
        "A per-row replay or revalidation of the 47 PASS rows at one pinned current SHA, with the evidence-SHA column filled for the 19 unbound rows.",
        "Owner replays at one pinned SHA.",
        S6_01,
    ),
)
add(
    "EQOA-A4-039",
    "WB12",
    "EXACT_BLOCKER",
    None,
    "NAME_COLLISION_NO_DEFECT_PROVEN",
    "A proven name collision, not a proven defect (low severity). The word defect is withdrawn.",
    True,
    _b(
        "Execution-evidence owner",
        "A caller-level proof that the two ProofReceipt names are confused, or the owner decision that the duplicate names stay (PROD-Q co-owner).",
        "Owner decision; Operator only if the names are changed.",
    ),
)
add(
    "EQOA-A4-047",
    "WB12",
    "EXACT_BLOCKER",
    None,
    "OPEN_EVIDENCE_GAP",
    "15 scenario-named modules; no scenario-contract owner is declared.",
    True,
    _b(
        "Architecture owner for scenario contracts",
        "The scenario-contract owner declaration and the list of scenario-facing contract types the owner governs.",
        "Operator names the owner (G-DEC).",
    ),
)
add(
    "EQOA-A5-010",
    "WB12",
    "EXACT_BLOCKER",
    None,
    "OPEN_CANDIDATES_FOR_OWNER",
    "Three candidate names (GraphEdge, GraphNode, PromotionStage), candidates not duplicates.",
    True,
    _b(
        "DUP-X owner",
        "Owner judgement (duplicate or distinct) for the three names, and a run of the DUP semantic matrix (ENT_AUDIT_X_SEMANTIC=1), which is Operator-mode.",
        "Operator-mode matrix run, then the owner judgement.",
        S6_01,
    ),
)
add(
    "EQOA-A8-020",
    "WB12",
    "EXACT_BLOCKER",
    None,
    "PARTIALLY_REFUTED",
    "LCI trusted tenant is implemented; the receipt tenant count is withdrawn; whether tenant_id is required on CompressionReceipt is open.",
    True,
    _b(
        "Token Optimization owner",
        "Decision whether tenant_id is required on the Token Optimization receipt attribution; the LCI plan owner checks the capabilities plan for the Protocol-v2 remediation item.",
        "Operator decision on receipt identity (G-DEC).",
    ),
)
add(
    "EQOA-A2-031",
    "WB12",
    "EXACT_BLOCKER",
    None,
    "NOT_PROVEN_DRIFT",
    "Roadmap lines 542, 618, 679 are an acceptance-time record; drift is not proven.",
    True,
    _b(
        "DUP-X owner",
        "The current result of the global NPSC-4.2 allowlist test (recorded 26 passed, 1 failed) at one pinned SHA, compared with the roadmap lines.",
        "Owner runs the test at a pinned SHA, then leaves or annotates the lines.",
        S6_01,
    ),
)

# Parts of EQOA-A2-030 (one owner and one consuming item per part).
A2_030_PARTS = [
    {
        "part": "a",
        "subject": "DUP-X requalification",
        "state": "CLOSED",
        "disposition": "COMPLETED_REQUALIFICATION",
        "owner": None,
        "consuming_item": None,
        "required_input": "none",
        "unblock_route": "none",
        "detail": "44 passed at 0d71b7212, reproduced by INDEPENDENT_VERDICT_2.md.",
    },
    {
        "part": "b",
        "subject": "Lost artefacts (exports/ROADMAP_REPLAY_X_B6_R2_FINAL_AUDIT.zip and the 44/480/32 acceptance logs)",
        "state": "EXACT_BLOCKER",
        "disposition": None,
        "owner": "Operator",
        "consuming_item": S7_07,
        "required_input": "The original files with digests, or a recorded D-2 accepted limitation. Reruns do not restore the files, and no 480 or 32 count is claimed.",
        "unblock_route": "Only the Operator can supply the originals or record the D-2 limitation; the S5-24 route that lists reruns does not restore them.",
        "detail": "S5-24 record names ARCH-FREEZE (Operator); consolidated here to the Operator.",
    },
    {
        "part": "c",
        "subject": "ROADMAP-REPLAY-X on a current revision",
        "state": "EXACT_BLOCKER",
        "disposition": None,
        "owner": "ECS-S5-31",
        "consuming_item": S6_01,
        "required_input": "A targeted replay run with an exit code on an identified current revision. The ECS-S5-36 run at 7b85af7ae (82 passed) is not current; the product delta since then includes sqlite_provider_invocation_store.py (AFS-W2-09, PR 1649).",
        "unblock_route": "ECS-S5-30 classifies the surface; ECS-S5-31 runs the replay or binds the surface to an owner task; ECS-S6-01 consumes it.",
        "detail": "S5-24 record names ECS-S5-30 and ECS-S5-31; consolidated here to ECS-S5-31 as the executing item.",
    },
    {
        "part": "d",
        "subject": "EBH-7 directory",
        "state": "EXACT_BLOCKER",
        "disposition": None,
        "owner": "Operator",
        "consuming_item": S6_01,
        "required_input": "A run of the whole tests/qualification/ebh_7/ directory (42 files) at an identified revision. Tracked logs are red (14 and 16 failed); CI full run 48957395618 had its gate-tests job cancelled; ci-run has no ebh7_p3_l3.",
        "unblock_route": "Heavy tests are Operator mode: the Operator starts the run, or a CI full run provides it.",
        "detail": "S5-24 record names Operator / ARCH-FREEZE; consolidated here to the Operator.",
    },
]

# W2 items: item -> (w2 id, ticket, result, state, revision anchor, evidence summary, negative-test evidence, open note)
W2 = {
    "ECS-S5-02": (
        "W2-01",
        "T-IGX-043-A",
        "MET",
        "6fb11eca9",
        "Met; ticket state implemented_pending_pt_q02 (PT-Q02 audit not claimed); no routed findings.",
        "NT-FC1-xx new tests (EVIDENCE.md line 26)",
        "PT-Q02 independent audit not claimed.",
    ),
    "ECS-S5-03": (
        "W2-02",
        "T-IGX-043-G",
        "MET",
        "a29a917f6",
        "Met; routed EQOA-A4-003 and EQOA-A4-004 are delivered fixes, gate run in ECS-S5-33 (PASS at a29a917f6).",
        "NT-ROW-001 and NT-WA-23",
        "PT-Q02 audit pending; residuals for PT-G01 not closed. A4-003 and A4-004 are outside the 51.",
    ),
    "ECS-S5-04": (
        "W2-03",
        "T-IGX-043-H",
        "MET",
        "6fb11eca9",
        "Met at 6fb11eca9; the stale ticket lifecycle state is an owner observation.",
        "none recorded in EVIDENCE.md",
        "Stale ticket lifecycle state (owner observation).",
    ),
    "ECS-S5-05": (
        "W2-04",
        "T-IGX-043-D",
        "MET",
        "1054041b5",
        "Met; 36 passed at 1054041b5.",
        "none recorded in EVIDENCE.md",
        "",
    ),
    "ECS-S5-06": (
        "W2-05",
        "T-IGX-043-I",
        "MET",
        "1054041b5",
        "Met; 54 passed at 1054041b5.",
        "negative tests in commit 94411240a (CHANGED-SINCE default-deny, evol_x mapping, FRZ attribution, FAST disclosure)",
        "",
    ),
    "ECS-S5-07": (
        "W2-06",
        "T-IGX-051-D",
        "NOT_MET",
        "a27671e78",
        "DEFECT recorded, not fixed: 241 passed, 5 failed, 23 skipped; five langchain-ollama cells fail because the extra llm-langchain-ollama is not installed.",
        "NT-RW-RUN-01..07 (red at base, commit a27671e78)",
        "Exact blocker: a run with the extras, or an Operator decision on the skip behaviour.",
    ),
    "ECS-S5-08": (
        "W2-07",
        "T-IGX-043-B/E",
        "MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Met.",
        "none recorded in EVIDENCE.md",
        "",
    ),
    "ECS-S5-09": (
        "W2-08",
        "T-IGX-044-F",
        "MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Met; a single Windows symlink skip is recorded.",
        "NT-E05-01..27 with controls C1, C2 (f44323f61, b565e6cee)",
        "",
    ),
    "ECS-S5-10": (
        "W2-09",
        "T-IGX-051-E",
        "MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Met.",
        "control leg NT-RW-REC-05 (6d6160657)",
        "",
    ),
    "ECS-S5-11": (
        "W2-10",
        "T-IGX-051-I",
        "MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Met.",
        "none recorded in EVIDENCE.md (points to ECS-S0-03 evidence)",
        "",
    ),
    "ECS-S5-12": (
        "W2-11",
        "T-IGX-051-B",
        "MET",
        "aac3246c6",
        "Met after correction (2026-12-10): D-1 and D-2 closed by e0707da88; 98+8 tests green at aac3246c6.",
        "none recorded in EVIDENCE.md",
        "The F-5 strict-root residue WL-K1-C-03..04 stays tracked and open.",
    ),
    "ECS-S5-13": (
        "W2-12",
        "record-2 residua",
        "PARTLY_MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Partly met: 5 of 7 merged and tested (60 passed). Two exact blockers (WL-K1-A-05..07 for F-1, WL-K1-C-03..04 for F-5) have no commit on development.",
        "NT-FC1-26 case 2 (F-4)",
        "Missing input: an approved ticket per batch plus an Operator or owner decision.",
    ),
    "ECS-S5-14": (
        "W2-13",
        "F-3/G-9/Part G",
        "PARTLY_MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Part G, G-09 and 052-E met (64 passed at 0dbba5ac5). External blockers: the A4-040 result (D-3 / X-5; does not gate S5/S6) and F-3 (no commit; ticket and owner decision missing).",
        "none recorded in EVIDENCE.md",
        "A4-040 is settled in ECS-S7-07.",
    ),
}


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def spec_routes():
    """Parse Appendix A.5 of the spec: item -> (count, [ids]) for the Campaign B work-area rows."""
    routes = {}
    for line in read(SPEC).splitlines():
        m = re.match(
            r"\|\s*(ECS-S5-(1[5-9]|2[0-6]))\s*\|\s*(WB\d\d) / EC-17\s*\|\s*(\d+)\s*\|\s*(EQOA-[^|]+?)\s*\|\s*$", line
        )
        if m:
            ids = [i.strip() for i in m.group(5).split(",")]
            if len(ids) != int(m.group(4)):
                raise SystemExit(f"spec A.5 count mismatch for {m.group(1)}: {m.group(4)} vs {len(ids)}")
            routes[m.group(1)] = (m.group(3), ids)
    return routes


def matrix_ids():
    return {json.loads(x)["original_id"] for x in read(MATRIX).splitlines() if x.strip()}


def first_line_with(text, word):
    for ln in text.splitlines():
        if word in ln.lower():
            return ln.strip()[:300]
    return ""


def need(cond, msg):
    if not cond:
        raise SystemExit(f"anchor check failed: {msg}")


def build_rows():
    routes = spec_routes()
    in_matrix = matrix_ids()
    spec_ids = []
    for item, (wb, ids) in routes.items():
        need(AREAS[wb][0] == item, f"area table maps {wb} to {AREAS[wb][0]}, spec says {item}")
        spec_ids += ids
    need(
        len(spec_ids) == 51 and len(set(spec_ids)) == 51,
        f"spec A.5 yields {len(spec_ids)} ids, {len(set(spec_ids))} distinct (expected 51)",
    )
    need(
        set(spec_ids) == set(F),
        f"finding table differs from spec A.5: missing {sorted(set(spec_ids) - set(F))}, extra {sorted(set(F) - set(spec_ids))}",
    )
    need(set(spec_ids) <= in_matrix, f"ids not in the master matrix: {sorted(set(spec_ids) - in_matrix)}")

    rows = []
    # W2 items
    for item in W2_ITEMS:
        w2id, ticket, result, anchor, ev, neg, openn = W2[item]
        evp = f"{CAMPAIGN}/{item}/EVIDENCE.md"
        need(anchor in read(evp), f"{item}: revision anchor {anchor} not in {evp}")
        rows.append(
            {
                "kind": "w2_item",
                "item": item,
                "w2_id": w2id,
                "ticket": ticket,
                "result": result,
                "state": "NOT_MET"
                if result == "NOT_MET"
                else ("PARTLY_MET_NO_INDEPENDENT_VERDICT" if result == "PARTLY_MET" else "MET_NO_INDEPENDENT_VERDICT"),
                "revision": anchor,
                "evidence": [evp],
                "evidence_summary": ev,
                "independent_verdict": None,
                "independence_statement": "No independent verdict file for this item is committed; the result rests on the producer record only.",
                "negative_test_evidence": neg,
                "open": openn,
                "verified_independently": False,
            }
        )
    # work areas
    area_rows = {}
    for wb, (item, disfile, vfile, overall, rev) in AREAS.items():
        vp = f"{CAMPAIGN}/{item}/{vfile}"
        vt = read(vp)
        need(overall in vt, f"{wb}: overall verdict {overall} not in {vp}")
        need(rev in vt, f"{wb}: run revision {rev} not in {vp}")
        need((ROOT / f"{CAMPAIGN}/{item}/{disfile}").exists(), f"{wb}: {disfile} missing")
        w3p = HISTORICAL_W3[wb]
        w3line = first_line_with(read(w3p), "**verdict")
        need("Verdict" in w3line, f"{wb}: no verdict line in {w3p}")
        hist = [
            {
                "file": w3p,
                "verdict": re.search(r"`(\w+)`", w3line).group(1),
                "note": "older W3 audit session verdict, kept visible",
            }
        ]
        for f, note in HISTORICAL_EXTRA.get(wb, []):
            need((ROOT / f"{CAMPAIGN}/{item}/{f}").exists(), f"{wb}: historical file {f} missing")
            hist.append({"file": f"{CAMPAIGN}/{item}/{f}", "verdict": "see note", "note": note})
        if wb == "WB10":
            h1 = read(f"{CAMPAIGN}/{item}/INDEPENDENT_VERDICT.md")
            need(
                "**FAIL**" in h1 and "4ea7721803ba47c927522569c79e38ebfbc223de" in h1,
                "WB10: verdict 1 must show FAIL and its run revision",
            )
        area_rows[wb] = {
            "item": item,
            "verdict_file": vp,
            "overall": overall,
            "revision": rev,
            "disposition_file": f"{CAMPAIGN}/{item}/{disfile}",
            "cor_file": f"{CAMPAIGN}/{item}/COR_DRV_CLS_RECORD.md",
            "history": hist,
            "independence": first_line_with(vt, "independen"),
        }
    # findings
    for item, (wb, ids) in routes.items():
        a = area_rows[wb]
        vt = read(a["verdict_file"])
        dt = read(a["disposition_file"]) + read(a["cor_file"])
        for fid in ids:
            short = fid.replace("EQOA-", "")
            need(short in dt, f"{fid}: not in disposition/COR files of {item}")
            need(short in vt, f"{fid}: not in verdict file {a['verdict_file']}")
            d = F[fid]
            need(d["wb"] == wb, f"{fid}: table says {d['wb']}, spec says {wb}")
            need(d["state"] in STATES, f"{fid}: bad state")
            need(d["disposition"] in DISPOSITIONS or d["disposition"] is None, f"{fid}: bad disposition")
            blk = d["blocker"]
            row = {
                "kind": "finding",
                "finding_id": fid,
                "work_area": wb,
                "item": item,
                "state": d["state"],
                "disposition": d["disposition"],
                "source_label": d["source_label"],
                "summary": d["summary"],
                "evidence": [a["disposition_file"], a["cor_file"]],
                "revision": a["revision"],
                "verdict_file": a["verdict_file"],
                "verdict": a["overall"],
                "verdict_covers_disposition": d["verdict_covers_disposition"],
                "latest_verdict_used": a["verdict_file"].rsplit("/", 1)[1],
                "history": a["history"],
                "blocker": None if blk is None else {**blk, "revision": a["revision"]},
                "blocker_kind": None
                if blk is None
                else ("exact_blocker" if d["state"] == "EXACT_BLOCKER" else "residual"),
                "residual_note": d["residual"],
                "ownership_split": d["split"],
                "accepted_limitation_decision": None,
            }
            if fid == "EQOA-A2-030":
                row["parts"] = A2_030_PARTS
            rows.append(row)
    # area rows
    for wb, a in area_rows.items():
        fr = [r for r in rows if r["kind"] == "finding" and r["work_area"] == wb]
        row = {
            "kind": "work_area",
            "work_area": wb,
            "item": a["item"],
            "finding_count": len(fr),
            "revision": a["revision"],
            "evidence": [a["disposition_file"], a["cor_file"]],
            "verdict_file": a["verdict_file"],
            "verdict": a["overall"],
            "independence_statement": a["independence"],
            "history": a["history"],
            "states": dict(sorted(collections.Counter(r["state"] for r in fr).items())),
            "negative_test_evidence": "see COR_DRV_CLS_RECORD.md section on negative tests",
        }
        if wb == "WB08":
            row.update(
                {
                    "state": "OPEN",
                    "result": "PARTIAL_REACHABILITY: 173 of 197 reachable, 24 unreachable (upper-bound static claim, not dormancy)",
                    "blocker": {
                        "owner": "Operator",
                        "required_input": "24 per-module owner decisions: MEMORY (EAC-DOM-015) 18, CONTEXT_ENGINEERING (EAC-DOM-016) 5 (4 inferred by tier), UNIFIED_CONTEXT_LIFECYCLE (EAC-DOM-017) 1; choices dormant-retire, dormant-keep-documented, wire-into-production, dynamic-or-test-only-by-design.",
                        "revision": a["revision"],
                        "unblock_route": "The Operator assigns the module owners and the owners decide per module.",
                        "consuming_item": S7_07,
                    },
                    "note": "Area row only; WB08 has no finding in the 51.",
                }
            )
        else:
            st = {r["state"] for r in fr}
            row["state"] = (
                "CLOSED"
                if st == {"CLOSED"}
                else (
                    "OPEN"
                    if "OPEN" in st or "EXACT_BLOCKER" in st or "CLOSED_WITH_RESIDUAL_BLOCKERS" in st
                    else "CLOSED"
                )
            )
            row["result"] = "closed" if row["state"] == "CLOSED" else "not closed: see the per-finding states"
        rows.append(row)
    # candidate outside the 51
    rows.append(
        {
            "kind": "candidate_outside_51",
            "candidate_id": "ECS-S5-19-C01",
            "work_area": "WB05",
            "item": "ECS-S5-19",
            "state": "OPEN",
            "summary": "intergrax/runtime/execution/context_engine_resolver.py:29 importlib.import_module without a guard; routed blocked.",
            "blocker": {
                "owner": "Operator",
                "required_input": "Security decision: option 1 guard, option 2 accepted-risk record.",
                "revision": AREAS["WB05"][4],
                "unblock_route": "Operator decision.",
                "consuming_item": S7_07,
            },
            "evidence": [f"{CAMPAIGN}/ECS-S5-19/PENDING_STAGES.md"],
        }
    )
    need(
        "ECS-S5-19-C01" in read(f"{CAMPAIGN}/ECS-S5-19/PENDING_STAGES.md")
        or "ECS-S5-19-C01" in read(f"{CAMPAIGN}/ECS-S5-19/COR_DRV_CLS_RECORD.md"),
        "ECS-S5-19-C01 not found in the ECS-S5-19 records",
    )
    return rows


def summarize(rows):
    f = [r for r in rows if r["kind"] == "finding"]
    w2 = [r for r in rows if r["kind"] == "w2_item"]
    wb = [r for r in rows if r["kind"] == "work_area"]
    return {
        "w2_items": len(w2),
        "work_areas": len(wb),
        "findings": len(f),
        "w2_states": dict(sorted(collections.Counter(r["state"] for r in w2).items())),
        "finding_states": dict(sorted(collections.Counter(r["state"] for r in f).items())),
        "dispositions": dict(sorted(collections.Counter(r["disposition"] or "NONE_EXACT_BLOCKER" for r in f).items())),
        "area_states": {r["work_area"]: r["state"] for r in wb},
        "exact_blockers": sorted(r["finding_id"] for r in f if r["state"] == "EXACT_BLOCKER"),
        "open_rows": sorted(r["finding_id"] for r in f if r["state"] == "OPEN"),
        "residual_blockers": sorted(r["finding_id"] for r in f if r["state"] == "CLOSED_WITH_RESIDUAL_BLOCKERS"),
        "blocker_owners": dict(sorted(collections.Counter(r["blocker"]["owner"] for r in f if r["blocker"]).items())),
        "accepted_limitations_with_d2_record": 0,
    }


def md_cell(s):
    return str(s).replace("|", "/").replace("\n", " ")


def render(rows, summ):
    f = [r for r in rows if r["kind"] == "finding"]
    L = [
        "# ECS-S5-27: Campaign B closure record",
        "",
        f"Specification: `{SPEC}`, task ECS-S5-27 (C-DSP, C-AUD; D-2 for accepted limitations).",
        "",
        "Generated by `build_campaign_b_closure.py` from committed records only; `--check` rebuilds and compares. This record decides nothing and writes no verdict. No test suite was run to produce it.",
        "",
        "## 1. Counts",
        "",
        f"- W2 items: {summ['w2_items']} of 13 (ECS-S5-02..14), each once.",
        f"- Work areas: {summ['work_areas']} of 12 (WB01..WB12, ECS-S5-15..26), each once.",
        f"- Findings: {summ['findings']} of 51, each once (set taken from specification Appendix A.5 and checked against the master finding matrix).",
        f"- Finding states: {json.dumps(summ['finding_states'])}.",
        f"- Section 1.8 dispositions on findings: {json.dumps(summ['dispositions'])}. An exact blocker is not a disposition.",
        "- Operator-accepted limitations with a recorded D-2 decision: 0. A row labelled as an accepted limitation without that decision is an exact blocker owned by the Operator (EQOA-A1-012).",
        "",
        "## 2. What is closed",
        "",
        "Closed means a section 1.8 disposition and an independent verdict that is not FAIL or BLOCKED and covers it. The latest verdict file per area is used; older FAIL or BLOCKED verdicts are listed in section 7.",
        "",
        "| Finding | Area | Disposition | Verdict (latest) | Revision |",
        "|---|---|---|---|---|",
    ]
    for r in f:
        if r["state"] in ("CLOSED", "CLOSED_WITH_RESIDUAL_BLOCKERS"):
            L.append(
                f"| {r['finding_id']} | {r['work_area']} | {r['disposition']} ({r['state']}) | {r['verdict']} | `{r['revision'][:9]}` |"
            )
    L += [
        "",
        "## 3. What is exactly blocked",
        "",
        "Each blocker names one owner, the required input, the revision at which it was established, the unblock route and the consuming item. Operator decisions are named, not taken.",
        "",
        "| Finding | Owner | Required input | Revision | Unblock route | Consuming item |",
        "|---|---|---|---|---|---|",
    ]
    for r in f:
        if r["blocker"] and r["state"] in ("EXACT_BLOCKER", "OPEN", "CLOSED_WITH_RESIDUAL_BLOCKERS"):
            b = r["blocker"]
            tag = "" if r["state"] == "EXACT_BLOCKER" else f" ({r['state']})"
            L.append(
                f"| {r['finding_id']}{tag} | {md_cell(b['owner'])} | {md_cell(b['required_input'])} | `{b['revision'][:9]}` | {md_cell(b['unblock_route'])} | {b['consuming_item']} |"
            )
    L += [
        "",
        "### 3.1 EQOA-A2-030, per part",
        "",
        "The ECS-S5-24 files are unchanged. They name two owners for parts (c) and (d), and their unblock route for the lost artefacts lists reruns that do not restore the files. This table consolidates one owner and one consuming item per part.",
        "",
        "| Part | Subject | State | Owner | Required input | Unblock route | Consuming item |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in A2_030_PARTS:
        L.append(
            f"| {p['part']} | {md_cell(p['subject'])} | {p['state']} | {p['owner'] or '-'} | {md_cell(p['required_input'])} | {md_cell(p['unblock_route'])} | {p['consuming_item'] or '-'} |"
        )
    L += ["", "## 4. Open rows", ""]
    for r in f:
        if r["state"] == "OPEN":
            L.append(
                f"- {r['finding_id']}: {r['summary']} The verdict does not cover the disposition, so the row is reported open."
            )
    wb08 = next(r for r in rows if r.get("work_area") == "WB08" and r["kind"] == "work_area")
    L += [
        f"- WB08 (area row, no finding): {wb08['result']}. {wb08['blocker']['required_input']}",
        "- ECS-S5-19-C01 (not one of the 51): importlib.import_module without a guard; needs an Operator security decision (guard or accepted-risk record).",
        "- W2 items: no independent verdict file is committed for any of the 13 items. They are not reported as independently verified. ECS-S5-07 is not met (defect recorded). ECS-S5-13 and ECS-S5-14 are partly met.",
        "",
        "## 5. Split of DIST-SCALE-X, TOOL-LIFE-X and SKILL-X",
        "",
        "Campaign B itself settles: EQOA-A7-030 part SSOT-D2 only. It does not settle DS-3, SSOT-D3, F-03, F-04 (EQOA-A7-030) or the SKILL-X requalification of EQOA-A2-027. These are owned by ECS-S5-34 (evidence currency, blockers B1..B5) and the program owners.",
        "ECS-S5-34 independent reviews in the repository: TOOL-LIFE-X `INDEPENDENT_REVIEW_TOOL_LIFE_X_RECHECK.md` ACCEPTED (after a NOT ACCEPTED review); SKILL-X `INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` ACCEPTED (after two NOT ACCEPTED reviews); DIST-SCALE-X `INDEPENDENT_REVIEW_DIST_SCALE_X.md` NOT ACCEPTED. Those reviews are ECS-S5-34 evidence; this record does not restate their outcome as a Campaign B closure.",
        "",
        "## 6. What is not proven",
        "",
        "- No finding is shown current at the joint qualification revision; that is ECS-S6-01. Every revision here is the run revision of the area.",
        "- The 13 W2 results are producer records without an independent verdict.",
        "- EQOA-A4-015, EQOA-A4-042 (COR additions) and EQOA-A2-027 contain work done after the verdict; the verdict does not cover that work.",
        "- Absence of a defect is not claimed where the verdict is CONFIRMED_SCOPED: the scope is the one in the verdict file.",
        "- No qualification status is changed here. Unresolved exact blockers are settled in ECS-S7-07 or consumed by ECS-S6-01 as listed.",
        "",
        "## 7. Verdict history (kept visible)",
        "",
        "| Area | Latest verdict (used) | Overall | Older verdicts |",
        "|---|---|---|---|",
    ]
    for r in [x for x in rows if x["kind"] == "work_area"]:
        hist = "; ".join(f"{h['file'].rsplit('/', 1)[1]}: {h['verdict']} ({md_cell(h['note'])})" for h in r["history"])
        L.append(f"| {r['work_area']} | `{r['verdict_file'].rsplit('/', 1)[1]}` | {r['verdict']} | {hist} |")
    L += [
        "",
        "## 8. Work areas",
        "",
        "| Area | Item | Revision | Verdict | State | Finding states |",
        "|---|---|---|---|---|---|",
    ]
    for r in [x for x in rows if x["kind"] == "work_area"]:
        L.append(
            f"| {r['work_area']} | {r['item']} | `{r['revision'][:9]}` | {r['verdict']} | {r['state']} | {md_cell(json.dumps(r['states']))} |"
        )
    L += [
        "",
        "## 9. W2 items",
        "",
        "| Item | W2 | Result | Revision | Independent verdict | Negative-test evidence | Open |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in [x for x in rows if x["kind"] == "w2_item"]:
        L.append(
            f"| {r['item']} | {r['w2_id']} | {r['result']} | `{r['revision'][:9]}` | none committed | {md_cell(r['negative_test_evidence'])} | {md_cell(r['open'])} |"
        )
    L += [
        "",
        "## 10. Findings",
        "",
        "| Finding | Area | State | Disposition | Source label | Verdict covers |",
        "|---|---|---|---|---|---|",
    ]
    for r in f:
        L.append(
            f"| {r['finding_id']} | {r['work_area']} | {r['state']} | {r['disposition'] or '-'} | {md_cell(r['source_label'])} | {r['verdict_covers_disposition']} |"
        )
    return "\n".join(L) + "\n"


def outputs():
    rows = build_rows()
    summ = summarize(rows)
    return {
        OUT_JSONL: "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows),
        OUT_SUMMARY: json.dumps(summ, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        OUT_RECORD: render(rows, summ),
    }


def main(argv):
    out = outputs()
    if "--check" in argv:
        bad = [p.name for p, text in out.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
        if bad:
            print("DIFFERENT: " + ", ".join(bad))
            return 1
        print("OK: committed files equal the rebuild")
        return 0
    for p, text in out.items():
        p.write_text(text, encoding="utf-8", newline="\n")
    print("written: " + ", ".join(p.name for p in out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
