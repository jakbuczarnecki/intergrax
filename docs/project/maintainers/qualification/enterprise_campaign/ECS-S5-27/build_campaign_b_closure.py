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
    "Refuted at the run revision (probe X1: 46 passed, 15 node ids present). The stale assertion (blocker 1) is corrected by DW1; one record-edit blocker remains.",
    True,
    _b(
        "ARCH-FREEZE owner",
        "Blocker 2: FRZ-CTL-01 wording in ARCH-FREEZE-owned records.",
        "The owner edits the wording; an independent check binds it.",
    ),
    "One residual record-edit blocker, owned by the ARCH-FREEZE owner.",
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
    "EXACT_BLOCKER",
    None,
    "CORRECTED_DOC_DRIFT",
    "Roadmap lines were edited at COR (b78241673), after the area verdict. The correction text is now independently verified (W2_INDEPENDENT_VERDICT.md: MET for the text; lines now 568 and 2233). The requalification of the old-SHA SKILL-X acceptance stays open, so the row is not closed.",
    False,
    _b(
        "SKILL-X acceptance owner",
        "The independent requalification of the old-SHA SKILL-X acceptance, bound to this finding.",
        "Requalification via ECS-S5-34 B2/B3; an independent check binds it.",
        S7_07,
    ),
    "Settled by Campaign B: the corrected wording only. Owned by ECS-S5-34: the SKILL-X requalification.",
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

DOABLE = f"{CAMPAIGN}/ECS-S5-27/doable_work"
W2_VERDICT = f"{CAMPAIGN}/ECS-S5-27/W2_INDEPENDENT_VERDICT.md"
W2_VERDICTS = f"{CAMPAIGN}/ECS-S5-27/W2_INDEPENDENT_VERDICTS.jsonl"
HANDOVER = f"{CAMPAIGN}/HANDOVER_2026-12-12.md"
LATER_REVISION = "6e0837090cf3301c1fb28e72c70fd3f24b846022"
# Refresh (2026-12-12): development head at which the rows were compared with what is merged.
REFRESH_BASE = "b0350ca2f78afe7fef0cf917f027e4444097c254"
MERGE_1692 = "ab8f14013bdc8bf9b29831451b3c6a29eb0ef50a"  # ECS-S5-13-RES
MERGE_1693 = "121b20632"  # ECS-S2-01-RP2 (verified head 1bcf93b91)
MERGE_1704 = "61113fe98cc8ae7fa017b705337f0077a66faaed"  # AFS-W2-09 Campaign B tenant record
AFS_W2_09 = "docs/project/maintainers/qualification/AFS_W2_09_TENANT_CAMPAIGN_B_RECORD.md"
DW_VERDICTS = {
    "DW1": (f"{DOABLE}/DW1_INDEPENDENT_VERDICT.md", "## Overall: PASS"),
    "DW2": (f"{DOABLE}/DW2_INDEPENDENT_VERDICT.md", "**Overall after re-verification: PASS**"),
}

# finding id -> (wave, evidence file, what was delivered, remaining required input | None keeps the blocker text)
LATER = {
    "EQOA-A2-047": (
        "DW1",
        "DW1_RECORD.md",
        "Blocker 1 delivered and verified: the historic-failure assertion is kept, node ids must resolve, seeded violation fails; producer run X1 46 passed (not re-run by the verifier). Only blocker 2 remains.",
        None,
    ),
    "EQOA-A4-020": (
        "DW1",
        "DW1_RECORD.md",
        "Seeded negative control delivered and verified. The verifier states that closure of the closed module list stays an owner call.",
        "The owner decision that the ratified closed list of 59 modules is acceptable (and whether the missing driver check is wanted), or that the seeded control closes the row.",
    ),
    "EQOA-A4-015": (
        "DW1",
        "DW1_RECORD.md",
        "Production-mode NexusLoop probe delivered; candidate defect confirmed by the verdict. 14 class-R rows: 0 settled, 4 partial, 10 not settled (row judgement not re-derived by the verifier).",
        "Per class-R row: propagate the posture (product correction with a negative test) or accept a documented non-strict path. Execution Engine owner for 12 rows; Governance owner for rows 8 and 46.",
    ),
    "EQOA-A4-039": (
        "DW1",
        "DW1_RECORD.md",
        "Caller analysis and guard test delivered and verified: the two ProofReceipt names are confused at no caller (absolute imports only).",
        "The owner decision whether the duplicate names stay (execution-evidence owner with the PROD-Q owner; Operator only if names change).",
    ),
    "EQOA-A2-031": (
        "DW1",
        "DW1_RECORD.md",
        "NPSC-4.2 gate file: 27 passed (producer log; not re-run by the verifier). The verdict names commit 59d0fe5d7 as the cause of the earlier failure (not bisected by a run).",
        "DUP-X owner decision: annotate or leave the roadmap lines that still say the allowlist FAIL is retained.",
    ),
    "EQOA-A7-009": (
        "DW1",
        "DW1_RECORD.md",
        "Structural proof tests named and run; no end-to-end proof of the five credential DTO tenant_id fields exists.",
        "An end-to-end proof of the five DTO fields, or an Operator disposition keeping N/A.",
    ),
    "EQOA-A7-031": (
        "DW1",
        "DW1_RECORD.md",
        "Targeted routed-proof replay done (E2E-14 needs the integrations-duckdb extra). Not the Operator-mode EBH-7 run.",
        "The EBH-7 owner's decision to close on the targeted replay, or the Operator-mode EBH-7 replay.",
    ),
    "EQOA-A5-010": (
        "DW1",
        "DW1_RECORD.md",
        "Three names compared and judged distinct (supported by the verdict, importer sets not re-derived).",
        "DUP-X owner confirmation and the Operator-mode semantic matrix run (ENT_AUDIT_X_SEMANTIC=1).",
    ),
    "EQOA-A8-006": (
        "DW2",
        "DW2_A8-006_HUB_TENANT_POINTERS.md",
        "A tenant/security pointer was added to the five hubs; the corrected sentence passed re-verification.",
        "Domain owners and PROD-Q accept that a pointer satisfies 'a rule section or pointer per hub', or add the sections.",
    ),
    "EQOA-A1-008": (
        "DW2",
        "DW2_A1-008_MATRIX_CORRECTION.md",
        "Exact matrix correction proposed, not applied.",
        "ARCH-FREEZE acceptance-matrix owner: apply or reject the proposal; map EBH-2E, EBH-2F-R1-R1, GOV-X1-GR10 and name the 12 rows.",
    ),
    "EQOA-A1-015": (
        "DW2",
        "DW2_A1-015_COUNT_REPRODUCTION.md",
        "Count 438 is not reproducible from the repository; corrected wording proposed, not applied.",
        "PROD-Q stage owner applies the wording, with an independent check; an exact 438 check needs a collection at 8b3db6763 (ECS-S6-01).",
    ),
    "EQOA-A2-043": (
        "DW2",
        "DW2_A2-043_CLOSURE_SHA_PER_SURFACE.md",
        "Closure SHA candidates per surface listed (producer inference).",
        "HARNESS-W4 owner confirms the certified SHA per surface and stage assignment; independent requalification at the joint revision.",
    ),
    "EQOA-A2-051": (
        "DW2",
        "DW2_A2-051_SELECTION_SEARCH.md",
        "Selection command and the 47 failure ids are not recoverable from the repository.",
        "QUAL-X owner supplies the original capture or command, or declares it unrecoverable (Operator D-2 if accepted as a limitation).",
    ),
    "EQOA-A3-019": (
        "DW2",
        "DW2_A3-019_PASS_ROW_PROOF.md",
        "Partial rerun: 5 files, 58 passed at the DW2 revision, confirmed by the verifier; stage batches, not per-row proof; HRN-01..08 not rerun.",
        "ARCH-FREEZE evidence reconciliation owner: per-row TEST_ID, rerun of HRN-01..08 and requalification at one pinned current SHA.",
    ),
    "EQOA-A4-045": (
        "DW2",
        "DW2_A4-045_MAPPING_TABLE.md",
        "Mapping table for the 12 classes delivered and verified as an input to the decision.",
        "PDC-X D8 artifact-reference owner: per class mapped, kept or retired, by the reserved path; independent check of the decision.",
    ),
    "EQOA-A7-003": (
        "DW2",
        "DW2_A7-003_CLOSED_WORLD_INVENTORY.md",
        "Closed-world inventory delivered (literal tokens only).",
        "ARCH-FREEZE owner: add the three ids to the reconciliation or exclude them with a reason, and decide whether DG-002 deferrals are debt.",
    ),
    "EQOA-A7-007": (
        "DW2",
        "DW2_A7-007_HARDCODING_LIST_CHECK.md",
        "Hardcoding list checked: 76 rows, 17 open.",
        "EBH-6 hardcoding owner decides the 17 open rows (Protocol 03 acceptance or ADR); DUP-X register owner supplies the register side.",
    ),
    "EQOA-A7-037": (
        "DW2",
        "DW2_A7-037_SKIP_COMPARISON.md",
        "Static skip comparison: 168 sites at 6e0837090, 164 outside the register; no run-time inventory.",
        "EBH-7 skip-register owner: whether skips outside EBH-7 need rows, and the disposition and owner of each.",
    ),
}

# HANDOVER section 4, decision O-5: each item and the closure row(s) that carry it.
O5_ITEMS = (
    ("OD-031", ("EQOA-A4-031",)),
    ("D-3 (A4-040 result)", ("EQOA-A4-040",)),
    ("D-2: accepted limitation or originals", ("EQOA-A1-012", "EQOA-A2-030")),
    ("ECS-S5-19-C01 security decision", ("ECS-S5-19-C01",)),
    ("Owners or decisions for A4-025, A4-042", ("EQOA-A4-025", "EQOA-A4-042")),
    (
        "Owners or decisions for A4-027, A7-013, A4-047, A8-020",
        ("EQOA-A4-027", "EQOA-A7-013", "EQOA-A4-047", "EQOA-A8-020"),
    ),
    ("24 WB08 modules", ("WB08",)),
    ("Full ENT-AUDIT run", ("EQOA-A5-015",)),
    ("Full EBH-7 directory run", ("EQOA-A2-030",)),
)

# HANDOVER section 5 findings that belong to Campaign B. None is one of the 51.
CARRIED = (
    (
        "CF-NEXUSLOOP-POSTURE",
        "Product defect candidate, confirmed by the DW1 verdict: NexusLoop builds the planner and the retry engine without the production posture its router gets; the retry engine can run an agent the router refuses. Whether a guard sits before agent_engine.py:150 is not traced.",
        "Execution Engine owner",
        "The posture decision (A4-015 rows) and an owned repair item; no campaign item owns the repair.",
        "Product defect candidate",
    ),
    (
        "CF-DSN-IN-ARGV",
        "Secret exposure candidate: p3_multiprocess_worker.py receives a DSN with its password in the process arguments. No item owns the repair; not verified by this dossier.",
        "Operator",
        "Assign an owner item (security is reserved) or decide the disposition.",
        "Secret exposure candidate",
    ),
    (
        "CF-S5-36-BLOCKERS",
        "ECS-S5-36 blockers B1 to B6 (ECS-S5-36/A5_007_EXACT_BLOCKERS.md): B3 to B5 have no owner and B6 is not covered. They go, with the A2-030 parts, into the ECS-S5-30, S5-31 and S6-01 briefs.",
        "Campaign orchestrator",
        "Name B1 to B6 and A2-030 parts in the ECS-S5-30, ECS-S5-31 and ECS-S6-01 briefs; an owner for B3 to B5 and B6.",
        "Carried brief input",
    ),
    (
        "CF-DW1-LOG-PATHS",
        "Some DW1 logs contain local paths although DW1_RECORD.md calls them sanitised; no secret was found. The logs also record no revision.",
        "ECS-S5-27-DW1 record owner",
        "Sanitise the logs or correct the record's wording.",
        "Evidence hygiene",
    ),
)

# W2 rows that are not met as a whole, or wait for an unmerged PR.
W2_BLOCKERS = {
    "ECS-S5-13": {
        **_b(
            "Operator (decisions E4 and E5, named O-6 in the hand-over); an independent verifier for the merged #1692 work",
            "E4 (EX-D6-01 / F-D6-02, D1-R017): a chosen durable audit backend with external anchor, or an accepted 'stated host duty' text. E5 (D6-11, defense_plugin.py:101 allow_unscoped=True): the tenant-less rule (K1-C recommends deny unless declared global). And an independent verdict on the work merged by #1692 (A-06, EX-D1-01, F-D5-12, EX-D1-04, C-03 per-root refusal table); the W2 verdict predates the merge, so no verdict covers it.",
            "The Operator records E4 and E5; an independent verifier then binds the merged residua to a verdict; the PostgreSQL contract test needs qual infra and was not run.",
        ),
        "revision": MERGE_1692,
    },
    "ECS-S5-14": {
        **_b(
            "Operator (A4-040, decision D-3)",
            "A4-040: decision D-3. F-3: the producer correction of #1692 (F-3 delivered as T-IGX-200-A, merged 7109a4d73 (#1039), follow-up 212509be2 (#1196); no 'Group D' record found) is not independently verified; an independent check of that correction is needed before F-3 is treated as met.",
            "Operator decision D-3 (ECS-S7-07); an independent verifier checks the F-3 correction.",
        ),
        "revision": MERGE_1692,
    },
}

# Earlier blocker text of the two W2 rows, kept as superseded (built before #1692 was merged).
W2_SUPERSEDED = {
    "ECS-S5-13": {
        "owner": "ECS-S5-13-RES executor (Operator for decision O-6)",
        "required_input": "Pending PR #1692 (draft, unmerged; hand-over record only, no product change): A-06 discovery test, C-03 composition test and EX-D1-01 re-verification, D5-12 and EX-D1-04, evidence corrections; Operator decision O-6 (E4 durable audit backend or stated host duty, E5 tenant-less rule).",
        "unblock_route": "Resume the goal, finish and merge PR #1692, then an independent verdict.",
        "open": "Missing input: an approved ticket per batch plus an Operator or owner decision.",
        "reason": "PR #1692 is merged (ab8f14013); an approved ticket is not a valid blocker (the Operator's order authorises the work).",
    },
    "ECS-S5-14": {
        "owner": "Operator (A4-040, D-3); campaign orchestrator (name the owner of the EC-F Group D hold on F-3)",
        "required_input": "A4-040: decision D-3. F-3: the hold is lifted or F-3 is dispositioned against its definition; the verdict could not find the definition or the hold's owner.",
        "unblock_route": "Operator decision D-3 (ECS-S7-07); the hold owner is identified and decides.",
        "open": "A4-040 is settled in ECS-S7-07.",
        "reason": "The ECS-S5-14 EVIDENCE.md correction merged in #1692 states that F-3 was delivered and no Group D record exists; that correction has no independent verdict.",
    },
}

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
        "required_input": "A targeted replay run with an exit code on an identified current revision. The ECS-S5-36 run at 7b85af7ae (82 passed) is not current. Newer: ECS-S2-01-RP2 (#1693, merge 121b20632) ran the six replay-x files at head 1bcf93b91 (verifier: 11 compat-x and replay-x files, exit 0, 204 passed), but its independent verdict is FAIL (COMPAT-X event-evolution gates red, F1) and it predates later product merges (#1704 61113fe98, #1706 2577c2f91, #1702 4701bf51f). Not bound to this surface and not claimed for part c.",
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
        "Merged by #1692 (ab8f14013), no independent verdict yet: the Operator decisions E4 and E5 (durable audit backend or stated host duty; tenant-less rule) and an independent verdict on the merged residua.",
    ),
    "ECS-S5-14": (
        "W2-13",
        "F-3/G-9/Part G",
        "PARTLY_MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Part G, G-09 and 052-E met (64 passed at 0dbba5ac5). External blockers: the A4-040 result (D-3 / X-5; does not gate S5/S6) and F-3 (no commit; ticket and owner decision missing).",
        "none recorded in EVIDENCE.md",
        "A4-040 is settled in ECS-S7-07 (decision D-3). F-3 correction (merged by #1692) has no independent verdict.",
    ),
}


W2_MERGED = {
    "ECS-S5-13": {
        "pr": 1692,
        "merge_commit": MERGE_1692,
        "record": f"{CAMPAIGN}/ECS-S5-13/EVIDENCE.md (Correction 2026-12-12)",
        "delivered": "A-06 (every production TaskRequest call site classified, test rw_rec_08), EX-D1-01 (attestation re-verified at revision build, admission and strict serving), F-D5-12 (existence oracle closed), EX-D1-04 read side verified; C-03 covered by a per-root refusal table; A-05, A-07, D6-09, EX-D8-01 delivered earlier; EX-D1-03 NOT_COMPOSED. Producer test run: 269 passed, PostgreSQL contract test not run.",
        "not_delivered": "E4 rows (EX-D6-01, D1-R017) and the E5 row (D6-11) stay open on Operator decisions.",
        "independent_verdict": "none; the W2 verdict is bound to 6e0837090, which predates the merge",
        "effect": "State stays EXACT_BLOCKER (PARTLY_MET); no row is promoted.",
    },
    "ECS-S5-14": {
        "pr": 1692,
        "merge_commit": MERGE_1692,
        "record": f"{CAMPAIGN}/ECS-S5-14/EVIDENCE.md (Correction 2026-12-12)",
        "delivered": "Record correction: F-3 was delivered as T-IGX-200-A (review PASS at fe6b33e45), merged 7109a4d73 (#1039), follow-up 212509be2 (#1196); no EC-F Group D record about F-3 exists.",
        "not_delivered": "The A4-040 blocker (decision D-3) is unchanged.",
        "independent_verdict": "none for the correction",
        "effect": "State stays EXACT_BLOCKER (PARTLY_MET); the 'hold owner' part of the blocker is replaced by an independent check of the correction.",
    },
}


# Blocker repairs of the refresh: the four parts were present but the owner was a role that does not
# exist or the required input did not name the exact items. Earlier values are kept under "blocker_superseded".
BLOCKER_REPAIRS = {
    "EQOA-A2-030": {
        "owner": "Operator (parts b and d); ECS-S5-31 (part c)",
        "required_input": "Part b: the original files with digests, or a recorded D-2 accepted limitation. Part c: a targeted ROADMAP-REPLAY-X run with an exit code on an identified current revision. Part d: a run of the whole tests/qualification/ebh_7/ directory (42 files) at an identified revision. Details in the parts table.",
        "unblock_route": "Part b: the Operator supplies the originals or records D-2. Part c: ECS-S5-30 classifies, ECS-S5-31 runs the replay or binds an owner task, ECS-S6-01 consumes it. Part d: the Operator starts the heavy run or a CI full run provides it.",
        "reason": "The row said 'See parts (b), (c), (d)' in two of its four fields.",
    },
    "EQOA-A4-027": {
        "owner": "Operator (reserved decision via PROD-Q; the TENANT-X owner prepares the per-site input)",
        "required_input": "A decision for each of five sites that use tenant 'lab': applications/lab_application/serving/fastapi_router.py:23, applications/intergrax_assistant_application/serving/fastapi_router.py:17, applications/poc_template_application/serving/fastapi_router.py:17, applications/lab_application/host/tool_wiring.py:105, applications/lab_application/mcp/server.py:35. Per site: accepted limitation (D-2) or defect. The five sites are unchanged at the refresh base.",
        "unblock_route": "The Operator decides per site; a defect gets a delivered fix with a negative test, an accepted limitation a D-2 record.",
        "reason": "The owner was a role below the reserved decision and the sites were not named in the row.",
    },
    "EQOA-A4-047": {
        "owner": "Operator (the scenario-contract owner is not yet named)",
        "required_input": "The Operator names the owner of scenario contracts (decision G-DEC); that owner then declares ownership and lists the scenario-facing contract types (classes, not module names) it governs.",
        "unblock_route": "The Operator names the owner; the owner files the declaration and the list; an independent check binds them.",
        "reason": "The listed owner does not exist yet; naming it is the Operator decision.",
    },
    "EQOA-A8-020": {
        "owner": "Operator (receipt identity and required-tenant rule); Token Optimization owner (input); LCI plan owner (tracking check)",
        "required_input": "Decision whether tenant_id is required on the Token Optimization receipt attribution (the receipt_id is equal for two tenants today, pinned by a test); the LCI plan owner checks the capabilities plan for the Protocol-v2 remediation item.",
        "unblock_route": "The Operator decides receipt identity (G-DEC); the owners then deliver a change or a justification; an independent check binds it.",
        "reason": "The row named the owner who prepares the input but the decision on receipt identity is the Operator's.",
    },
    "EQOA-A7-013": {
        "owner": "Operator (decision); PDC-X owner D6 (ownership record)",
        "required_input": "Close or reword EDER-F-0192 (VERIFICATION_PENDING) and EDER-D-0111 ('await MCP-SERVER-X P8') using the 42-passed run, and state the impact for FRZ-SEC-04 and FRZ-TEN-11. The modules passing does not show they cover every R017 exposure aspect.",
        "unblock_route": "The Operator decides; the PDC-X D6 owner files the record; an independent check binds it.",
        "reason": "Owner and Operator were merged in one cell without saying who decides.",
    },
    "EQOA-A4-025": {
        "owner": "Operator (the CONFIG-X owner is not named yet; proposed by the record)",
        "required_input": "The Operator assigns the CONFIG-X owner; that owner decides (1) whether to extend the ambient-environment scan from intergrax/runtime to the rest of intergrax/, agents/ and applications/ (needs a classification of their reads) and (2) whether AMBIENT backend, webhook and secret selection from process env is acceptable.",
        "unblock_route": "The Operator assigns the owner; the owner decides; an independent check binds the result.",
        "reason": "The owner was 'Operator' without the two questions the owner has to answer.",
    },
    "EQOA-A4-042": {
        "owner": "Operator (no package owner for intergrax/globals is named)",
        "required_input": "The Operator assigns a package owner for intergrax/globals; the CONFIG-X owner documents the .env.example values.",
        "unblock_route": "The Operator assigns the owner; the owner acts; an independent check binds it.",
        "reason": "Unchanged substance; the missing owner is now named as the Operator decision.",
    },
    "EQOA-A4-034": {
        "owner": "HARNESS-W4 owner (one sentence); Operator (reserved design decision, PROD-Q)",
        "required_input": "One owner sentence on the retry-budget owner (PROD-Q), a reserved design decision.",
        "unblock_route": "The HARNESS-W4 owner states the sentence; the Operator decides the reserved design question; an independent check binds it.",
        "reason": "The row did not say who takes the reserved decision.",
    },
}

# Later merged work that touches a finding row; none of it changes a state. Record: AFS_W2_09 NT table.
MERGED_SINCE_FINDINGS = {
    "EQOA-A4-015": (
        "NT-02 | A4-015",
        "NT-02 PASS: the strict tier-2 context takes its posture from the host and refuses without host admission configuration. This covers the harness host path; the 14 class-R rows are not re-judged. The NexusLoop posture candidate is owned by ECS-X-POSTURE.",
    ),
    "EQOA-A4-027": (
        "NT-04a | A4-027",
        "NT-04a PASS and NT-04b (AST detector for the literal 'default' tenant over the product tree). The record states that the detector matches only the literal 'default', so the 'lab' sites are outside it; the five sites are unchanged at the refresh base.",
    ),
    "EQOA-A4-007": (
        "NT-06 | A4-007",
        "NT-06 PASS: runtime refusal tests for caller-side importlib.import_module (test_a4007_caller_import_refusal.py) and the two gate entry points. Whether they cover context_engine_resolver.py (candidate C01) is not shown.",
    ),
    "EQOA-A7-031": (
        "NT-16 | A7-031",
        "NT-16 PASS: test_xd06_provider_boundary.py and 10 equivalent proof nodes of the eight EBH-7 skips executed and passing. The record states that EBH7-XDM-010, -016 and -029 carry no tenant assertion. This is not the Operator-mode EBH-7 run.",
    ),
    "EQOA-A8-020": (
        "NT-11 | A8-020",
        "NT-11 PASS: tenant scope of the two document bridges. The record states that a test pins the receipt_id as equal for two tenants (tenant is in the attribution, not in the id) and does not close that gap.",
    ),
}
MERGED_SINCE_VERDICT = "none in the repository: the record cites independent reviews of 42b85f0ff and 8ee76391e in its text, but no verdict file exists; not used for any closure"

# Sites of A4-027 and the C01 line, checked by --check so that a change to them is noticed.
A4_027_SITES = (
    ("applications/lab_application/serving/fastapi_router.py", 23, 'tenant_id: str = "lab"'),
    ("applications/intergrax_assistant_application/serving/fastapi_router.py", 17, 'tenant_id: str = "lab"'),
    ("applications/poc_template_application/serving/fastapi_router.py", 17, 'tenant_id: str = "lab"'),
    ("applications/lab_application/host/tool_wiring.py", 105, 'tenant_id="lab",'),
    ("applications/lab_application/mcp/server.py", 35, 'default_tenant_id="lab",'),
)
C01_SITE = ("intergrax/runtime/execution/context_engine_resolver.py", 29, "importlib.import_module(module_path)")

# CF-NEXUSLOOP-POSTURE: owning item (order of the refresh; there is no ECS-X-POSTURE record in the repository).
POSTURE_OWNING_ITEM = "ECS-X-POSTURE"

# Decisions only the Operator can take. Options are the ones recorded in the sources, none is chosen here.
OPERATOR_DECISIONS = (
    (
        "OD-031",
        "Operator only",
        ("EQOA-A4-031",),
        "Explicit fail-closed on the unset UAEP assembly path (uaep_executor.py:373), knowing partial hosts will stop?",
        "Accept OD-031 (a Composer then adds the fail-closed branch and four negative tests, per the unlock packet); no other option is recorded (the conditional skip stays).",
        "Accepted: partial hosts stop. Not accepted: A4-031 stays open.",
    ),
    (
        "D-3",
        "Operator only",
        ("EQOA-A4-040",),
        "Disposition of the A4-040 result (X-5): four Tier-3 entrypoints call uvicorn.run directly.",
        "Fix, or an accepted exception (DISPOSITION_RECORD of ECS-S5-23); DP-19 and the G-01 ceiling gate govern meanwhile.",
        "Does not gate S5 or S6; A4-040 stays open and ECS-S7-07 cannot settle it without D-3.",
    ),
    (
        "D-2 (a)",
        "Operator only",
        ("EQOA-A1-012",),
        "Accept the breadth limitation of the COMPAT-X R5 closure (one gate; 4 of 20 test files ran at PT25)?",
        "Accept as a scoped limitation under D-2, or a fix (a wider run).",
        "No D-2 record: the row stays an exact blocker and no accepted limitation is counted.",
    ),
    (
        "D-2 (b)",
        "Operator only",
        ("EQOA-A2-030",),
        "Part b: the lost artefacts (ROADMAP_REPLAY_X_B6_R2_FINAL_AUDIT.zip and the 44/480/32 acceptance logs).",
        "Supply the original files with digests, or record a D-2 accepted limitation. Reruns do not restore them.",
        "Without either, part b stays blocked and no 480 or 32 count is claimed.",
    ),
    (
        "C01",
        "Operator only",
        ("ECS-S5-19-C01",),
        "importlib.import_module without a guard at context_engine_resolver.py:29 (security; unchanged at the refresh base).",
        "Option 1: a guard (product change with a negative test). Option 2: an accepted-risk record.",
        "A4-007 keeps its residual blocker until decided.",
    ),
    (
        "A4-025",
        "Operator only",
        ("EQOA-A4-025",),
        "Who is the CONFIG-X owner, and is classification without removal acceptable for the tiers other than intergrax/runtime and for AMBIENT selection from process env?",
        "Assign the CONFIG-X owner (proposed by the record); the owner decides the two questions.",
        "Other tiers stay unclassified.",
    ),
    (
        "A4-042",
        "Operator only",
        ("EQOA-A4-042",),
        "Who is the package owner of intergrax/globals?",
        "Assign the owner (the CONFIG-X owner documents the .env.example values).",
        "The residual stays open.",
    ),
    (
        "A4-027",
        "Operator only",
        ("EQOA-A4-027",),
        "For each of the five 'lab' tenant sites: accepted limitation or defect? Who is the owner (TENANT-X owner, PROD-Q)?",
        "Keep as lab-only (a D-2 record), or replace by a bound tenant (a fix with a negative test).",
        "Without it no site can be routed to correction.",
    ),
    (
        "A4-047",
        "Operator only",
        ("EQOA-A4-047",),
        "Who owns scenario contracts?",
        "Name the owner (none is recorded); the owner then declares ownership and lists the contract types.",
        "15 scenario-named modules stay without an owner.",
    ),
    (
        "A7-013",
        "Operator only",
        ("EQOA-A7-013",),
        "Close or reword EDER-F-0192 and EDER-D-0111, and state the impact for FRZ-SEC-04 and FRZ-TEN-11.",
        "Close, or reword (the 42-passed run is the evidence).",
        "R017 stays an open or deferred obligation in the register and the FRZ matrix.",
    ),
    (
        "A8-020",
        "Operator only",
        ("EQOA-A8-020",),
        "Is tenant_id required on the Token Optimization receipt attribution (receipt identity)?",
        "Required, or optional as today (a test pins an equal receipt_id for two tenants).",
        "The receipt identity gap stays documented, not closed.",
    ),
    (
        "WB08",
        "Operator only",
        ("WB08",),
        "Per module for 24 unreachable modules (MEMORY 18, CONTEXT_ENGINEERING 5, UNIFIED_CONTEXT_LIFECYCLE 1): who owns each and what is its fate?",
        "dormant-retire, dormant-keep-documented, wire-into-production, dynamic-or-test-only-by-design.",
        "The 24 modules stay an upper-bound reachability claim, not dormancy.",
    ),
    (
        "A5-015",
        "Operator only",
        ("EQOA-A5-015",),
        "Start a full ENT-AUDIT run (Operator mode) on a freeze-candidate SHA?",
        "Start the run on the freeze-candidate SHA; none other recorded.",
        "ECS-S6-01 has no full ENT-AUDIT evidence.",
    ),
    (
        "EBH-7",
        "Operator only",
        ("EQOA-A2-030", "EQOA-A7-028", "EQOA-A7-031"),
        "Run the whole tests/qualification/ebh_7/ directory (42 files) at an identified revision, and decide OD-EBH7-SCOPE-RESIDUAL (open) and W1-PROD-DELTA (RETAIN).",
        "Operator-mode run, or a CI full run; for A7-031 the EBH-7 owner may instead close on the targeted replay.",
        "Part d of A2-030 and A7-028 stay blocked; tracked EBH-7 logs are red.",
    ),
    (
        "E4",
        "Operator only",
        ("ECS-S5-13",),
        "ECS-S5-13 E4: durable audit backend for EX-D6-01 / F-D6-02 and D1-R017 (vendor and production configuration).",
        "A chosen durable audit backend with external anchor, or an accepted 'stated host duty' text.",
        "The two rows stay open; a new vendor is reserved.",
    ),
    (
        "E5",
        "Operator only",
        ("ECS-S5-13",),
        "ECS-S5-13 E5: tenant-less rule for D6-11 (defense_plugin.py:101 passes allow_unscoped=True).",
        "Deny unless declared global (K1-C recommendation); or keep as is.",
        "Stricter is a security-posture change; otherwise D6-11 stays open.",
    ),
    (
        "A7-030",
        "Operator only",
        ("EQOA-A7-030",),
        "DS-3: a post-correction SHA and the go for AR-54 / PT-Q08; SSOT-D3 (PROD-Q / TOOL-LIFE-X owner); F-03 and F-04 plan text.",
        "Give the SHA and the go and a fresh auditor; decide SSOT-D3; give the plan text.",
        "Four parts of A7-030 stay exact blockers.",
    ),
    (
        "A2-023",
        "Operator only",
        ("EQOA-A2-023",),
        "Designate the reviewer of the closure-record audit and the full P0 scope run.",
        "Designate a reviewer (none recorded).",
        "No independent audit, the row stays blocked.",
    ),
    (
        "CF-DSN-IN-ARGV",
        "Operator only",
        ("CF-DSN-IN-ARGV",),
        "p3_multiprocess_worker.py receives a DSN with its password in the process arguments (secret exposure candidate).",
        "Assign an owner item, or decide the disposition (security is reserved).",
        "No item owns the repair.",
    ),
    (
        "A7-009 / A2-051 / A4-034 / A4-039",
        "Operator or owner route",
        ("EQOA-A7-009", "EQOA-A2-051", "EQOA-A4-034", "EQOA-A4-039"),
        "Alternatives the Operator may take instead of the owner route: A7-009 keep N/A; A2-051 accept as a limitation (D-2); A4-034 reserved design decision (retry budget, PROD-Q); A4-039 only if the duplicate names change.",
        "As listed; the owner route is the recorded primary.",
        "Each row keeps its owner blocker.",
    ),
)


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

    for sfile, sline, stext in (*A4_027_SITES, C01_SITE):
        sl = read(sfile).splitlines()
        need(len(sl) >= sline and stext in sl[sline - 1], f"refresh anchor moved: {sfile}:{sline} {stext}")
    rows = []
    verdicts = {v["id"]: v for v in (json.loads(x) for x in read(W2_VERDICTS).splitlines() if x.strip())}
    need(set(W2_ITEMS) <= set(verdicts), "a W2 item has no independent verdict")
    need(verdicts["EQOA-A2-027-CORRECTION"]["verdict"] == "MET", "A2-027 correction verdict changed")
    for wave, (vfile, anchor_text) in DW_VERDICTS.items():
        need(anchor_text in read(vfile), f"{wave}: overall PASS not in {vfile}")
    # W2 items
    for item in W2_ITEMS:
        w2id, ticket, result, anchor, ev, neg, openn = W2[item]
        evp = f"{CAMPAIGN}/{item}/EVIDENCE.md"
        need(anchor in read(evp), f"{item}: revision anchor {anchor} not in {evp}")
        v = verdicts[item]
        need(v["verdict"] in ("MET", "PARTLY_MET"), f"{item}: unexpected verdict {v['verdict']}")
        closed = v["verdict"] == "MET"
        need(closed != (item in W2_BLOCKERS), f"{item}: verdict {v['verdict']} and blocker table disagree")
        rows.append(
            {
                "kind": "w2_item",
                "item": item,
                "w2_id": w2id,
                "ticket": ticket,
                "result": v["verdict"],
                "producer_record_result": result,
                "state": "CLOSED" if closed else "EXACT_BLOCKER",
                "revision": anchor,
                "verified_revision": LATER_REVISION,
                "evidence": [evp, W2_VERDICTS],
                "evidence_summary": ev,
                "independent_verdict": W2_VERDICT,
                "independence_statement": first_line_with(read(W2_VERDICT), "the verifier produced none"),
                "verdict_evidence": v["evidence"],
                "verdict_remaining_work": v["remaining_work"],
                "negative_test_evidence": neg,
                "open": openn,
                "blocker": None if closed else {"revision": LATER_REVISION, **W2_BLOCKERS[item]},
                "superseded": None if closed else [W2_SUPERSEDED[item]],
                "merged_since_dossier": [] if closed else [W2_MERGED[item]],
                "verified_independently": True,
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
            if fid in LATER:
                wave, efile, delivered, remaining = LATER[fid]
                need(short in read(f"{DOABLE}/{efile}"), f"{fid}: not in {efile}")
                row["later_evidence"] = {
                    "wave": wave,
                    "file": f"{DOABLE}/{efile}",
                    "verdict_file": DW_VERDICTS[wave][0],
                    "delivered": delivered,
                }
                if remaining:
                    row["blocker"] = {**row["blocker"], "required_input": remaining, "revision": LATER_REVISION}
            if fid == "EQOA-A2-027":
                row["later_evidence"] = {
                    "wave": "W2",
                    "file": W2_VERDICTS,
                    "verdict_file": W2_VERDICT,
                    "delivered": "Correction text independently verified (MET).",
                }
            if fid == "EQOA-A2-030":
                row["parts"] = A2_030_PARTS
            if fid in BLOCKER_REPAIRS:
                rep = BLOCKER_REPAIRS[fid]
                need(row["blocker"], f"{fid}: blocker repair for a row without a blocker")
                fields = ("owner", "required_input", "unblock_route")
                row["blocker_superseded"] = {**{k: row["blocker"][k] for k in fields}, "reason": rep["reason"]}
                row["blocker"] = {**row["blocker"], **{k: rep[k] for k in fields}}
            if fid in MERGED_SINCE_FINDINGS:
                anchor, delivered = MERGED_SINCE_FINDINGS[fid]
                need(anchor in read(AFS_W2_09), f"{fid}: '{anchor}' not in the AFS-W2-09 record")
                row["merged_since_dossier"] = [
                    {
                        "pr": 1704,
                        "merge_commit": MERGE_1704,
                        "record": AFS_W2_09,
                        "delivered": delivered,
                        "independent_verdict": MERGED_SINCE_VERDICT,
                        "effect": "No state change; the blocker stands.",
                    }
                ]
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
                    "state": "EXACT_BLOCKER",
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
        elif {r["state"] for r in fr} == {"CLOSED"}:
            row.update({"state": "CLOSED", "result": "closed", "blocker": None})
        else:
            blocked = [r for r in fr if r["state"] != "CLOSED"]
            row.update(
                {
                    "state": "EXACT_BLOCKER",
                    "result": "not closed: see the per-finding rows",
                    "blocker": {
                        "owner": "; ".join(sorted({r["blocker"]["owner"] for r in blocked})),
                        "required_input": "Per finding row: " + ", ".join(r["finding_id"] for r in blocked),
                        "revision": a["revision"],
                        "unblock_route": "Each finding row names its unblock route.",
                        "consuming_item": ", ".join(sorted({r["blocker"]["consuming_item"] for r in blocked})),
                    },
                }
            )
        rows.append(row)
    # candidate outside the 51
    rows.append(
        {
            "kind": "candidate_outside_51",
            "candidate_id": "ECS-S5-19-C01",
            "work_area": "WB05",
            "item": "ECS-S5-19",
            "state": "EXACT_BLOCKER",
            "summary": "intergrax/runtime/execution/context_engine_resolver.py:29 importlib.import_module without a guard; routed blocked.",
            "blocker": {
                "owner": "Operator",
                "required_input": "Security decision: option 1 guard, option 2 accepted-risk record.",
                "revision": AREAS["WB05"][4],
                "unblock_route": "Operator decision.",
                "consuming_item": S7_07,
            },
            "evidence": [f"{CAMPAIGN}/ECS-S5-19/PENDING_STAGES.md"],
            "checked_at_refresh": f"Unchanged at {REFRESH_BASE[:9]}: {C01_SITE[0]}:{C01_SITE[1]} still calls {C01_SITE[2]} without a guard.",
        }
    )
    need(
        "ECS-S5-19-C01" in read(f"{CAMPAIGN}/ECS-S5-19/PENDING_STAGES.md")
        or "ECS-S5-19-C01" in read(f"{CAMPAIGN}/ECS-S5-19/COR_DRV_CLS_RECORD.md"),
        "ECS-S5-19-C01 not found in the ECS-S5-19 records",
    )
    handover = read(HANDOVER)
    for needle in (
        "Product defect candidate",
        "Secret exposure candidate",
        "B3 to B5 have no owner",
        "DW1 logs contain local paths",
    ):
        need(needle in handover, f"hand-over finding not found: {needle}")
    for cid, summary, owner, required, category in CARRIED:
        rows.append(
            {
                "kind": "carried_finding",
                "carried_id": cid,
                "category": category,
                "state": "EXACT_BLOCKER",
                "summary": summary,
                "blocker": {
                    **_b(owner, required, "Owner acts; an independent check binds it."),
                    "revision": LATER_REVISION,
                },
                "evidence": [HANDOVER],
            }
        )
        if cid == "CF-NEXUSLOOP-POSTURE":
            r = rows[-1]
            r["blocker_superseded"] = {
                "owner": r["blocker"]["owner"],
                "required_input": r["blocker"]["required_input"],
                "reason": "An owning item now exists (stated in the order of this refresh).",
            }
            r["owning_item"] = POSTURE_OWNING_ITEM
            r["owning_item_status"] = (
                "in progress (stated in the order of the refresh; no record of the item exists in the repository at "
                + REFRESH_BASE[:9]
                + ")"
            )
            r["fix_claimed"] = False
            r["blocker"] = {
                **r["blocker"],
                "owner": "Execution Engine owner (repair item ECS-X-POSTURE)",
                "required_input": "The posture decision (A4-015 rows) and the repair, owned by ECS-X-POSTURE (in progress). No fix is claimed here and the repair has no verdict.",
            }
    by_id = {
        r.get("finding_id") or r.get("candidate_id") or r.get("work_area"): r for r in rows if r["kind"] != "w2_item"
    }
    for name, ids in O5_ITEMS:
        for i in ids:
            need(by_id[i].get("blocker"), f"O-5 {name}: {i} carries no blocker")
    keyed = {}
    for r in rows:
        k = (
            r["item"]
            if r["kind"] == "w2_item"
            else (r.get("finding_id") or r.get("candidate_id") or r.get("carried_id") or r.get("work_area"))
        )
        keyed[k] = r
    for did, _kind, ids, _q, _o, _c in OPERATOR_DECISIONS:
        for i in ids:
            need(
                i in keyed and keyed[i].get("blocker"),
                f"Operator decision {did}: row {i} is missing or carries no blocker",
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
        "refresh": {
            "base": REFRESH_BASE,
            "rows_with_changed_facts": sorted(
                (r.get("finding_id") or r.get("item") or r.get("candidate_id") or r.get("carried_id"))
                for r in rows
                if r.get("blocker_superseded")
                or r.get("superseded")
                or r.get("merged_since_dossier")
                or r.get("checked_at_refresh")
            ),
            "states_changed": 0,
        },
        "operator_decisions": [{"id": d[0], "kind": d[1], "rows": list(d[2])} for d in OPERATOR_DECISIONS],
        "work_area_states": dict(sorted(collections.Counter(r["state"] for r in wb).items())),
        "rows_not_closed": {
            "w2_items": sum(r["state"] != "CLOSED" for r in w2),
            "work_areas": sum(r["state"] != "CLOSED" for r in wb),
            "findings": sum(r["state"] != "CLOSED" for r in f),
            "candidates_outside_51": sum(r["kind"] == "candidate_outside_51" for r in rows),
            "carried_findings": sum(r["kind"] == "carried_finding" for r in rows),
        },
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
        f"- W2 states: {json.dumps(summ['w2_states'])}. Work area states: {json.dumps(summ['work_area_states'])}.",
        f"- Rows not closed, each with an exact blocker: {json.dumps(summ['rows_not_closed'])}. Area rows aggregate their finding rows.",
        f"- Section 1.8 dispositions on findings: {json.dumps(summ['dispositions'])}. An exact blocker is not a disposition.",
        f"- Refresh against development at `{REFRESH_BASE[:9]}`: no row changed state; rows whose facts changed are listed in sections 4.4 and 4.5. Operator decisions are in section 3.2.",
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
    L += [
        "",
        "### 3.2 Decisions only the Operator can take",
        "",
        "Named, not taken. The options are the ones recorded in the sources. 'Operator only' means no owner can settle it; the last row lists alternatives to an owner route.",
        "",
        "| Decision | Kind | Rows | Question | Options already recorded | Consequence |",
        "|---|---|---|---|---|---|",
    ]
    for did, kind, ids, q, o, c in OPERATOR_DECISIONS:
        L.append(f"| {md_cell(did)} | {kind} | {', '.join(ids)} | {md_cell(q)} | {md_cell(o)} | {md_cell(c)} |")
    wb08 = next(r for r in rows if r.get("work_area") == "WB08" and r["kind"] == "work_area")
    L += [
        "",
        "## 4. Blocked rows that are not findings",
        "",
        f"- WB08 (area row, no finding), owner {wb08['blocker']['owner']}: {wb08['result']}. {wb08['blocker']['required_input']}",
        "- ECS-S5-19-C01 (not one of the 51), owner Operator: importlib.import_module without a guard; security decision (guard or accepted-risk record).",
    ]
    for r in [x for x in rows if x["kind"] == "w2_item" and x["blocker"]]:
        b = r["blocker"]
        L.append(
            f"- {r['item']} ({r['result']}), owner {b['owner']}: {b['required_input']} Route: {b['unblock_route']}"
        )
    L += [
        "",
        "### 4.1 Operator items (hand-over section 4, O-5)",
        "",
        "Named only; no decision is taken here.",
        "",
        "| O-5 item | Rows that carry it |",
        "|---|---|",
    ]
    L += [f"| {name} | {', '.join(ids)} |" for name, ids in O5_ITEMS]
    L += [
        "",
        "### 4.2 Carried findings (hand-over section 5)",
        "",
        "Not part of the 51. Not carried, because they belong to other items: ECS-S3-09 V6-1 and V6-2, the ECS-S5-43 bindings, the #1670 review remark.",
        "",
        "| Id | Finding | Owner | Required input | Consuming item |",
        "|---|---|---|---|---|",
    ]
    for r in [x for x in rows if x["kind"] == "carried_finding"]:
        b = r["blocker"]
        L.append(
            f"| {r['carried_id']} | {md_cell(r['summary'])} | {md_cell(b['owner'])} | {md_cell(b['required_input'])} | {b['consuming_item']} |"
        )
    L += [
        "",
        "### 4.3 Later evidence folded in (DW1 #1687, DW2 #1686, W2 #1681)",
        "",
        "Each wave has an independent verdict with overall PASS (DW2 after a FAIL that was corrected). The evidence narrows blockers; no finding row is closed by it.",
        "",
        "| Finding | Wave | Delivered | Evidence file |",
        "|---|---|---|---|",
    ]
    for r in f:
        if "later_evidence" in r:
            e = r["later_evidence"]
            L.append(
                f"| {r['finding_id']} | {e['wave']} | {md_cell(e['delivered'])} | `{e['file'].rsplit('/', 1)[1]}` |"
            )
    L += [
        "",
        "",
        "### 4.4 Merged since the dossier was built (#1692, #1704, #1693)",
        "",
        "No row is promoted. An independent verdict is named for each item; where there is none the work is recorded as delivered by the producer and the blocker stands.",
        "",
        "| Row | PR and merge commit | Delivered | Independent verdict | Effect |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        for m in r.get("merged_since_dossier") or []:
            key = r.get("finding_id") or r["item"]
            L.append(
                f"| {key} | #{m['pr']} `{m['merge_commit'][:9]}` | {md_cell(m['delivered'])} | {md_cell(m['independent_verdict'])} | {md_cell(m['effect'])} |"
            )
    L.append(
        f"| EQOA-A2-030 part c | #1693 `{MERGE_1693}` | Replay-X rerun at 1bcf93b91 (six files, plus compat-x: 204 passed in the verifier's run). | ECS-S2-01 REPIN_2_INDEPENDENT_VERDICT.md: FAIL (COMPAT-X gates red; not caused by the PR) | State stays EXACT_BLOCKER; see the part c row of 3.1. |"
    )
    L += [
        "",
        "### 4.5 Superseded values (kept)",
        "",
        "| Row | Earlier value | Superseded by | Reason |",
        "|---|---|---|---|",
    ]
    for r in rows:
        key = r.get("finding_id") or r.get("carried_id") or r.get("item")
        if r.get("blocker_superseded"):
            e = r["blocker_superseded"]
            L.append(
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])} | {md_cell(r['blocker']['owner'])} | {md_cell(e['reason'])} |"
            )
        for e in r.get("superseded") or []:
            L.append(
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])}; route: {md_cell(e['unblock_route'])}; open: {md_cell(e['open'])} | {md_cell(r['blocker']['owner'])} | {md_cell(e['reason'])} |"
            )
    L += [
        "",
        "### 4.6 CF-NEXUSLOOP-POSTURE and ECS-S5-19-C01 at the refresh",
        "",
        f"- CF-NEXUSLOOP-POSTURE now has an owning item, {POSTURE_OWNING_ITEM}, in progress (stated in the order of this refresh; no record of the item exists in the repository at `{REFRESH_BASE[:9]}`). No fix is claimed and the row stays an exact blocker.",
        f"- ECS-S5-19-C01: unchanged at `{REFRESH_BASE[:9]}` ({C01_SITE[0]}:{C01_SITE[1]}).",
        "",
        "## 5. Split of DIST-SCALE-X, TOOL-LIFE-X and SKILL-X",
        "",
        "Campaign B itself settles: EQOA-A7-030 part SSOT-D2 only. It does not settle DS-3, SSOT-D3, F-03, F-04 (EQOA-A7-030) or the SKILL-X requalification of EQOA-A2-027. These are owned by ECS-S5-34 (evidence currency, blockers B1..B5) and the program owners.",
        "ECS-S5-34 independent reviews in the repository: TOOL-LIFE-X `INDEPENDENT_REVIEW_TOOL_LIFE_X_RECHECK.md` ACCEPTED (after a NOT ACCEPTED review); SKILL-X `INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` ACCEPTED (after two NOT ACCEPTED reviews); DIST-SCALE-X `INDEPENDENT_REVIEW_DIST_SCALE_X.md` NOT ACCEPTED. Those reviews are ECS-S5-34 evidence; this record does not restate their outcome as a Campaign B closure.",
        "",
        "## 6. What is not proven",
        "",
        "- No finding is shown current at the joint qualification revision; that is ECS-S6-01. Every revision here is the run revision of the area.",
        "- The W2 verdicts are bound to 6e0837090 and re-ran one test file per item (205 passed, reported by that verdict); the other recorded files were not re-run by it. ECS-S5-07 was run with an existing local environment, not a lock-resolved uv run.",
        "- EQOA-A4-042 (COR additions) contains work done after the area verdict; that verdict does not cover it.",
        "- ECS-S5-13 residua were merged by #1692 (ab8f14013) but have no independent verdict (the W2 verdict predates the merge); E4 and E5 are open. Not claimed as closed.",
        "- The AFS-W2-09 tenant record (#1704) has no verdict file in the repository; it narrows evidence on five rows and closes none.",
        f"- {POSTURE_OWNING_ITEM} is stated in the order of this refresh as in progress; the repository holds no record of it at the refresh base.",
        "- This dossier itself has no independent verdict yet; until it has one ECS-S5-27 is not accepted.",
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
        "| Item | W2 | Producer record | Independent verdict | State | Record revision | Negative-test evidence | Open |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in [x for x in rows if x["kind"] == "w2_item"]:
        L.append(
            f"| {r['item']} | {r['w2_id']} | {r['producer_record_result']} | {r['result']} | {r['state']} | `{r['revision'][:9]}` | {md_cell(r['negative_test_evidence'])} | {md_cell(r['open'])} |"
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
