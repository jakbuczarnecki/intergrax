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
REV_V2 = "4a143eb83ce74aa23d3f0b3674dd4f71251713e3"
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
            "Operator (decisions E4 and E5, named O-6 in the hand-over); orchestrator role (designates the independent verifier of PR 1725, b1d6fa20b)",
            "E4 (EX-D6-01 / F-D6-02, D1-R017): a chosen durable audit backend with external anchor, or an accepted 'stated host duty' text. E5 (D6-11): the tenant-less rule is at tenant_scope.py:31-32, not at defense_plugin.py:101, so flipping allow_unscoped does not close it (V2-9); K1-C recommends deny unless declared global. PR #1692 is covered by ECS-S5-13/INDEPENDENT_VERDICT_2.md (PASS WITH FINDINGS, bound to 4a143eb83); its findings V2-4 (RES-AB-5), V2-5 and V2-6 (PostgreSQL A-05 contract tests never run) stay open. A-07 is delivered for dispute_sim, legal and LKW (PR 1725, b1d6fa20b) and the vendor_knowledge composition has no production caller; PR 1725 has no independent verification.",
            "The Operator records E4 and E5; the orchestrator designates an independent verifier (role reviewer or independent-quality-auditor) for PR 1725; the PostgreSQL contract test needs qualification infrastructure and was not run.",
        ),
        "revision": REV_V2,
    },
    "ECS-S5-14": {
        **_b(
            "Operator (A4-040, decision D-3)",
            "A4-040: decision D-3 (reserved, ECS-S7-07). F-3 is independently verified as MET by ECS-S5-13/INDEPENDENT_VERDICT_2.md (bound to 4a143eb83), with finding V2-8: the identification of F-3 with T-IGX-200-A rests on the shared test file name, no document names the pair.",
            "Operator decision D-3 (ECS-S7-07). V2-8 is a documentation caveat for the record owner (task ECS-S5-14), not a blocker.",
        ),
        "revision": REV_V2,
    },
}

# Earlier blocker text of the two W2 rows, kept as superseded (built before #1692 was merged).
W2_SUPERSEDED = {
    "ECS-S5-13": {
        "owner": "ECS-S5-13-RES executor (Operator for decision O-6)",
        "required_input": "Pending PR #1692 (draft, unmerged; hand-over record only, no product change): A-06 discovery test, C-03 composition test and EX-D1-01 re-verification, D5-12 and EX-D1-04, evidence corrections; Operator decision O-6 (E4 durable audit backend or stated host duty, E5 tenant-less rule).",
        "unblock_route": "Resume the goal, finish and merge PR #1692, then an independent verdict.",
        "open": "Missing input: an approved ticket per batch plus an Operator or owner decision.",
        "reason": "PR #1692 is merged (ab8f14013) and INDEPENDENT_VERDICT_2.md (V2-3) names this closure statement as stale; an approved ticket is not a valid blocker (the Operator's order authorises the work).",
    },
    "ECS-S5-14": {
        "owner": "Operator (A4-040, D-3); campaign orchestrator (name the owner of the EC-F Group D hold on F-3)",
        "required_input": "A4-040: decision D-3. F-3: the hold is lifted or F-3 is dispositioned against its definition; the verdict could not find the definition or the hold's owner.",
        "unblock_route": "Operator decision D-3 (ECS-S7-07); the hold owner is identified and decides.",
        "open": "A4-040 is settled in ECS-S7-07.",
        "reason": "The ECS-S5-14 EVIDENCE.md correction merged in #1692 states that F-3 was delivered and no Group D record exists; INDEPENDENT_VERDICT_2.md verified it as MET (caveat V2-8), so the hold-owner question is closed.",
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
        "No blocker (R1 correction): the verdict (MET at 6e0837090) invalidated the recorded blocker. Residual, low, test-only: the five langchain-ollama cells fail instead of skipping when langchain_core is absent, and the producer record is not superseded by a lock-resolved uv run with the extras (INDEPENDENT_VERDICT W2, ECS-S5-07).",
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
        "Merged by #1692 (ab8f14013) and covered by INDEPENDENT_VERDICT_2.md (PASS WITH FINDINGS at 4a143eb83). Open: the Operator decisions E4 and E5, and an independent verification of PR 1725 (A-07 for LKW; no verification exists).",
    ),
    "ECS-S5-14": (
        "W2-13",
        "F-3/G-9/Part G",
        "PARTLY_MET",
        "0dbba5ac5f2e61e2bce016d57223f4822a5f9864",
        "Part G, G-09 and 052-E met (64 passed at 0dbba5ac5). External blockers: the A4-040 result (D-3 / X-5; does not gate S5/S6) and F-3 (no commit; ticket and owner decision missing).",
        "none recorded in EVIDENCE.md",
        "A4-040 is settled in ECS-S7-07 (decision D-3). The F-3 correction (merged by #1692) is independently verified as MET (INDEPENDENT_VERDICT_2.md, caveat V2-8).",
    ),
}


W2_MERGED = {
    "ECS-S5-13": {
        "pr": 1692,
        "merge_commit": MERGE_1692,
        "record": f"{CAMPAIGN}/ECS-S5-13/EVIDENCE.md (Correction 2026-12-12)",
        "delivered": "A-06 (every production TaskRequest call site classified, test rw_rec_08), EX-D1-01 (attestation re-verified at revision build, admission and strict serving), F-D5-12 (existence oracle closed), EX-D1-04 read side verified; C-03 covered by a per-root refusal table; A-05, A-07, D6-09, EX-D8-01 delivered earlier; EX-D1-03 NOT_COMPOSED. Producer test run: 269 passed, PostgreSQL contract test not run.",
        "not_delivered": "E4 rows (EX-D6-01, D1-R017) and the E5 row (D6-11) stay open on Operator decisions.",
        "independent_verdict": "ECS-S5-13/INDEPENDENT_VERDICT_2.md: PASS WITH FINDINGS, bound to 4a143eb83 (covers PR 1692 only; A-07 partly met at that revision)",
        "effect": "State stays EXACT_BLOCKER (PARTLY_MET): E4 and E5 need the Operator; no row is promoted.",
    },
    "ECS-S5-14": {
        "pr": 1692,
        "merge_commit": MERGE_1692,
        "record": f"{CAMPAIGN}/ECS-S5-14/EVIDENCE.md (Correction 2026-12-12)",
        "delivered": "Record correction: F-3 was delivered as T-IGX-200-A (review PASS at fe6b33e45), merged 7109a4d73 (#1039), follow-up 212509be2 (#1196); no EC-F Group D record about F-3 exists.",
        "not_delivered": "The A4-040 blocker (decision D-3) is unchanged.",
        "independent_verdict": "ECS-S5-13/INDEPENDENT_VERDICT_2.md: F-3 MET (caveat V2-8: identification by file name only)",
        "effect": "State stays EXACT_BLOCKER (PARTLY_MET): only the A4-040 decision D-3 remains; the F-3 part is independently verified.",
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
    return apply_r1(rows)


# ======================================================================================
# ECS-S5-27-R1: answers INDEPENDENT_VERDICT.md (F1..F6) and records the merges up to R1_BASE.
# Every claim below is checked against a committed file by apply_r1 (need). No state is promoted
# without a merged commit and a code or test location at the R1 base.
# ======================================================================================
R1_BASE = "2172be0a08e5febb4e203ece90afc8bcc2bc54b8"
ROLE_REGISTRY = "governance/agent-control-plane/role_registry.yaml"
R0_VERDICT = f"{CAMPAIGN}/ECS-S5-27/INDEPENDENT_VERDICT.md"
V2_VERDICT = f"{CAMPAIGN}/ECS-S5-13/INDEPENDENT_VERDICT_2.md"
M1508 = "66c91ba42326aff5cf15f32e6243da9c1d09e127"
M1522 = "bf9b0fa32f43d9ac43a3cc3a2d6525dfd8d94421"
M1534 = "de68ef76585df80c2c4f2d62176101883a0e73b0"
M1658 = "e8b0079296642f14e3e285cc9b746c0732780233"
M1708 = "6ea64894684ac0739988a2ccb270f16d1852e820"
M1709 = "4a143eb83ce74aa23d3f0b3674dd4f71251713e3"
M1715 = "933af5845136e66bea78d75792fa414bea0e0beb"
M1717 = "8120018b3ebc5061268a23d5e2c8064ee7f7d925"
M1725 = "b1d6fa20bc58b0793ecbb205c5204951f5c9093f"
LOCAL_PATH = re.compile(r"[A-Za-z]:[\\/]+(?:Projekty|Users)|/Users/|/home/[a-z]")


def _m(pr, commit, record, delivered, verdict, effect):
    return {
        "pr": pr,
        "merge_commit": commit,
        "record": record,
        "delivered": delivered,
        "independent_verdict": verdict,
        "effect": effect,
    }


NO_VERDICT_1708 = "none: no independent verdict names this PR (PRs 1708, 1715 and 1717 are producer work)"
R1_MERGED = {
    "EQOA-A4-015": [
        _m(
            1708,
            M1708,
            "tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py",
            "production_mode added to TaskPlanner, RetryEngine, nexus_llm_plan_builder and nexus_plan_bridge, propagated by graph_executor and nexus_loop (ECS-X-POSTURE).",
            NO_VERDICT_1708,
            "No state change: A4-015 stays an exact blocker; the class-R rows it narrows are listed in section 4.6.",
        ),
        _m(
            1715,
            M1715,
            "tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py",
            "HandoffCoordinator takes production_mode; handoff target selection follows the router posture (ECS-X-POSTURE-HANDOFF).",
            NO_VERDICT_1708,
            "No state change; see section 4.6.",
        ),
        _m(
            1717,
            M1717,
            "tests/unit/applications/test_ecs_x_posture_host_planner.py",
            "The host posture is passed to the planner built from the planning spec (ECS-X-POSTURE-HOST).",
            NO_VERDICT_1708,
            "No state change; see section 4.6.",
        ),
    ],
    "EQOA-A4-042": [
        _m(
            1508,
            M1508,
            f"{CAMPAIGN}/ECS-S5-20/COR_DRV_CLS_RECORD.md (COR-b)",
            "Override test tests/unit/globals/test_global_settings_env_override.py (negative proven by the producer), configuration reference correction in docs/project/technical/guides/PLATFORM_CONFIGURATION.md.",
            "none: ECS-S5-20/V_AUD_INDEPENDENT_VERIFICATION.md was written before this PR and does not name the override test; it covers the neutral defaults only",
            "No state change. The closure covers only what the verdict covered (neutral defaults); the COR additions are producer work.",
        )
    ],
    "EQOA-A2-049": [
        _m(
            1522,
            M1522,
            f"{CAMPAIGN}/ECS-S5-21/COR_DRV_CLS_RECORD.md",
            "Residual of the classifier fixed in tests only (tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py and test_trace_x_p6_restart_resume_directory_prefix.py), with a negative test that fails before and passes after.",
            "ECS-S5-21/V_AUD_INDEPENDENT_VERIFICATION.md (#1518) covers the refutation and notes the residual; it predates this PR, so the test added for the residual has no verdict",
            "No state change. The closure covers the refutation; the COR test for the residual is producer work.",
        )
    ],
    "EQOA-A6-007": [
        _m(
            1534,
            M1534,
            f"{CAMPAIGN}/ECS-S5-25/COR_DRV_CLS_RECORD.md",
            "Corrected probe tests/qualification/enterprise_campaign/s5_25/_corrected_probes.py (rejects an empty manifest id set) and negative tests.",
            "none: ECS-S5-25/V_AUD_INDEPENDENT_VERIFICATION.md (#1525) predates this PR and does not name the corrected probe",
            "No state change. The closure covers what the verdict covered; the corrected probe is producer work.",
        )
    ],
    "ECS-S5-08": [
        _m(
            1658,
            M1658,
            "tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py (17 insertions, 1 deletion)",
            "AFS-W2-08 diagnostic repairs touched the cited test file (wiring audit key, diag-final strict proof, typed AST lookups). The cited node test_audit_ideal_30_4_production_capacity still exists. R1 re-ran that node and the S5-10 file in one process: 3 passed (producer re-run, not independent).",
            "none: INDEPENDENT_VERDICT W2 (ECS-S5-08 MET at 6e0837090) states the test files were unchanged; that no longer holds for this file",
            "No state change. The verdict covers the file as it was at 6e0837090, not this change.",
        )
    ],
    "ECS-S5-10": [
        _m(
            1692,
            "ab8f14013bdc8bf9b29831451b3c6a29eb0ef50a",
            "tests/unit/queueing/test_rw_recovery_producer_identity.py (59 lines added: A-06 discovery test)",
            "PR 1692 added the A-06 production-enqueue-site discovery test to the cited file. R1 re-ran the file: passed (producer re-run, not independent).",
            "ECS-S5-13/INDEPENDENT_VERDICT_2.md (bound to 4a143eb83) names and mutation-checked this file (entry removed from NO_CALLER_IDENTITY_SITES: 1 failed); the earlier W2 verdict predates the change",
            "No state change. The added test is independently verified by INDEPENDENT_VERDICT_2.md; the rest of the W2 verdict is unchanged.",
        )
    ],
    "ECS-S5-13": [
        _m(
            1725,
            M1725,
            f"{CAMPAIGN}/ECS-S5-13/EVIDENCE.md (A-07 row and Correction 2026-12-12)",
            "A-07 delivered for the LKW composition: the LKW sync worker is drained at hosted shutdown (new test tests/hosting/test_hosted_sync_runtime_drain.py under the local workspace application). The vendor_knowledge composition has no production caller. V2-2 and V2-9 record fixes.",
            "none: PR 1725 has no independent verification; INDEPENDENT_VERDICT_2.md (4a143eb83) predates it and says A-07 was partly met",
            "No state change: E4 and E5 stay open on the Operator.",
        )
    ],
}
R1_CLOSURE_SCOPE = {
    "EQOA-A4-042": "Covers the neutral defaults proven by the verdict. The override test and the configuration reference correction added at COR (#1508) are producer work without a verdict.",
    "EQOA-A2-049": "Covers the refutation of the classifier claim. The test added at COR (#1522) for the residual is producer work without a verdict.",
    "EQOA-A6-007": "Covers the refutation scoped to intergrax/ and agents/. The corrected probe added at COR (#1534) is producer work without a verdict.",
}
R1_VERDICT_ABSENT = (
    ("EQOA-A4-042", f"{CAMPAIGN}/ECS-S5-20/V_AUD_INDEPENDENT_VERIFICATION.md", "test_global_settings_env_override"),
    ("EQOA-A6-007", f"{CAMPAIGN}/ECS-S5-25/V_AUD_INDEPENDENT_VERIFICATION.md", "_corrected_probes"),
)

# F4: existing refusal tests of the closed W2 items (pytest.raises counted by grep at R1_BASE, not run).
W2_NEG_R1 = {
    "ECS-S5-04": (
        "Refusal assertions found by grep at the R1 base: tests/unit/applications/test_wb_import_allowlist.py (7 pytest.raises). tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py and tests/unit/applications/test_wb_serving_bind_defaults.py hold none; the other four files of the recorded run were not examined by R1. No revert-and-fail (seeded negative) run is recorded.",
        (
            "tests/unit/applications/test_wb_import_allowlist.py",
            "tests/unit/architecture/test_rw_bnd05_provider_switch_gate.py",
            "tests/unit/applications/test_wb_serving_bind_defaults.py",
        ),
    ),
    "ECS-S5-05": (
        "Refusal assertions found by grep at the R1 base: tests/unit/distributed/contracts/test_kv_durability_attestation.py (5 pytest.raises), tests/unit/distributed/test_redis_kv_store_durability.py (1), tests/unit/skills/test_skill_execution_pinning_durability_guard.py (1). The SQLite durability file was not examined by R1. No revert-and-fail run is recorded.",
        (
            "tests/unit/distributed/contracts/test_kv_durability_attestation.py",
            "tests/unit/distributed/test_redis_kv_store_durability.py",
            "tests/unit/skills/test_skill_execution_pinning_durability_guard.py",
        ),
    ),
    "ECS-S5-08": (
        "Refusal assertions found by grep at the R1 base: test_fc2_otlp_composition_fail_closed.py (2 pytest.raises), test_fc2_sandbox_composition_fail_closed.py (3), test_fc2_queue_worker_fail_closed.py (3) under tests/unit/applications/, and tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py (4). No revert-and-fail run is recorded.",
        (
            "tests/unit/applications/test_fc2_otlp_composition_fail_closed.py",
            "tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py",
            "tests/unit/applications/test_fc2_queue_worker_fail_closed.py",
            "tests/unit/runtime/capacity/test_fc2_capacity_fail_closed.py",
        ),
    ),
    "ECS-S5-11": (
        "Refusal assertions found by grep at the R1 base: tests/unit/applications/test_a4007_caller_import_refusal.py (9 pytest.raises) and test_a4007_certification_import_refusal.py (2); tests/unit/scripts/test_a4007_migration_gate_allowlist.py holds none. EVIDENCE.md points to ECS-S0-03 for a negative test; R1 did not re-read it. No revert-and-fail run is recorded.",
        (
            "tests/unit/applications/test_a4007_caller_import_refusal.py",
            "tests/unit/applications/test_a4007_certification_import_refusal.py",
            "tests/unit/scripts/test_a4007_migration_gate_allowlist.py",
        ),
    ),
    "ECS-S5-12": (
        "Refusal assertions found by grep at the R1 base: tests/unit/runtime/security/test_rw_supply_fail_open_set.py (4 pytest.raises), tests/unit/rag/embedding/test_fc3_embedding_selector_fail_closed.py (6); test_rw_supply_strict_validator_refuses_weak.py and tests/unit/scripts/test_rw_supply_static_secret_gate.py hold none (they assert on returned values). No revert-and-fail run is recorded.",
        (
            "tests/unit/runtime/security/test_rw_supply_fail_open_set.py",
            "tests/unit/rag/embedding/test_fc3_embedding_selector_fail_closed.py",
            "tests/unit/applications/test_rw_supply_strict_validator_refuses_weak.py",
            "tests/unit/scripts/test_rw_supply_static_secret_gate.py",
        ),
    ),
}
W2_NEG_VERDICT2 = {
    "ECS-S5-13": "INDEPENDENT_VERDICT_2.md mutation runs at 4a143eb83: re-verify call removed (4 failed, 18 passed), build-time re-verify removed and old branches restored (sup_01f, sup_13b[memory], sup_13b[file] failed), NO_CALLER_IDENTITY_SITES entry removed (1 failed).",
    "ECS-S5-14": "INDEPENDENT_VERDICT_2.md (F-3): the test file restored to 7109a4d73^ gives 5 failed, 3 passed; the HEAD file 8 passed. This is the only seeded negative on the row; Part G, G-09 and 052-E have none recorded.",
}

# F5: owner resolution. Atoms of a blocker owner are matched by prefix; an unknown atom fails the build.
PROGRAM_OWNER_PREFIXES = (
    "DUP-X",
    "EBH-6",
    "EBH-7",
    "HARNESS-W4",
    "PROD-Q",
    "PDC-X",
    "QUAL-X",
    "Execution Engine",
    "Execution-evidence",
    "Integrations owner",
    "Tenant platform",
    "TENANT-X",
    "Token Optimization",
    "LCI plan",
    "SKILL-X",
    "CONFIG-X",
    "SCENARIO-FACTORY-X",
    "TOOL-LIFE-X",
    "Governance",
    "RAG",
    "ECS-",
    "Operator-tier",
)
OWNER_PREFIXES = (
    (
        "Operator",
        "reserved authority",
        "Operator (human); acts only on the reserved decision the row names (specification 1.7, core Reserved list)",
    ),
    (
        "orchestrator",
        "role",
        "role orchestrator (role_registry.yaml): assigns ordinary work to the implementer role and designates the independent check",
    ),
    (
        "an independent verifier",
        "role",
        "role reviewer or independent-quality-auditor (role_registry.yaml), designated by the orchestrator; no named session",
    ),
    ("task ECS-S5-27", "task", "campaign task ECS-S5-27 (sub-item ECS-S5-27-DW1 produced the DW1 record)"),
    ("ECS-S5-3", "task", "campaign task named in the label (specification block of that task)"),
    (
        "ARCH-FREEZE",
        "program authority",
        "ARCH-FREEZE deciding authority (specification 1.7); no record names a person or session",
    ),
)
GENERIC_OWNERS = {
    "Campaign orchestrator": "orchestrator (role in role_registry.yaml)",
    "ECS-S5-27-DW1 record owner": "task ECS-S5-27 (sub-item ECS-S5-27-DW1 produced the record)",
}
ASSIGNED_BY = "orchestrator role assigns ordinary work to the implementer role; independent checks go to the reviewer or independent-quality-auditor role; no record names a person or session"


def split_owner(label):
    out, depth, cur = [], 0, ""
    for ch in label:
        depth += (ch == "(") - (ch == ")")
        if ch == ";" and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    out.append(cur.strip())
    return [x for x in out if x]


def resolve_owner(label):
    """Return the resolution of every atom of an owner label, or None for an atom nobody can resolve."""
    res = []
    for atom in split_owner(label):
        atom = atom[4:] if atom.startswith("the ") else atom
        for pre, kind, text in OWNER_PREFIXES:
            if atom.startswith(pre):
                res.append({"label": atom, "kind": kind, "resolves_to": text})
                break
        else:
            for pre in PROGRAM_OWNER_PREFIXES:
                if atom.startswith(pre):
                    res.append(
                        {
                            "label": atom,
                            "kind": "register owner (program or stage label)",
                            "resolves_to": f"{pre} as named in the master finding matrix or the register; no record names a person or session",
                        }
                    )
                    break
            else:
                return None
    return res


def unresolved_owners(rows):
    bad = []
    for r in rows:
        b = r.get("blocker")
        if b and resolve_owner(b["owner"]) is None:
            bad.append(
                f"{r.get('finding_id') or r.get('item') or r.get('carried_id') or r.get('work_area')}: {b['owner']}"
            )
    return bad


def local_path_leaks(texts):
    return sorted(name for name, t in texts.items() if LOCAL_PATH.search(t))


# F6: reservation class of every decision-table entry (specification 1.7 D-1..D-5, core Reserved list).
DECISION_CLASS = {
    "OD-031": ("reserved", "D-4 requirement change: partial hosts stop (OD-031)"),
    "D-3": ("reserved", "D-3"),
    "D-2 (a)": ("reserved", "D-2 accepted limitation of a finding"),
    "D-2 (b)": (
        "reserved",
        "D-2 accepted limitation of a finding (the other option, supplying the original files, is ordinary)",
    ),
    "C01": ("reserved", "security (core Reserved list); option 2 is an accepted-risk record (D-2)"),
    "A4-025": (
        "ordinary",
        "naming the CONFIG-X owner and its classification work is in none of D-1..D-5 or the core Reserved list; accepting AMBIENT selection as a limitation would be D-2",
    ),
    "A4-042": ("ordinary", "assigning a package owner is in none of D-1..D-5 or the core Reserved list"),
    "A4-027": (
        "mixed",
        "keeping the five lab sites as accepted limitations is D-2 (reserved); replacing them by a bound tenant is a fix (ordinary)",
    ),
    "A4-047": ("ordinary", "naming the scenario-contract owner is in none of D-1..D-5 or the core Reserved list"),
    "A7-013": (
        "ordinary",
        "register wording by the PDC-X D6 owner; reserved (D-2) only if the impact moves to or from BLOCKS",
    ),
    "A8-020": (
        "ordinary",
        "product design decision of the Token Optimization owner; reserved (D-4) only if it changes a stated requirement",
    ),
    "WB08": ("ordinary", "per-module ownership and fate; reserved (D-4) only if a module is excluded from scope"),
    "A5-015": (
        "reserved",
        "Operator-mode heavy run (core Test budget, IGX_OPERATOR_HEAVY_TESTS=1); not a D-1..D-5 decision",
    ),
    "EBH-7": (
        "reserved",
        "Operator-mode heavy run (core Test budget); OD-EBH7-SCOPE-RESIDUAL is a scope decision (D-4)",
    ),
    "E4": ("reserved", "D-4 new vendor and production configuration"),
    "E5": ("reserved", "security and production configuration (core Reserved list, D-4)"),
    "A7-030": (
        "mixed",
        "SSOT-D3 owner statement, F-03 and F-04 plan text, the post-correction SHA and a fresh auditor are ordinary; a go that needs an Operator-mode run is reserved (core Test budget)",
    ),
    "A2-023": (
        "ordinary",
        "designating a reviewer is orchestrator work (an agent session may be designated); a broad P0 run, if needed, is Operator-mode (core Test budget)",
    ),
    "A7-009 / A2-051 / A4-034 / A4-039": (
        "mixed",
        "the owner route is ordinary; accepting A2-051 as a limitation is D-2; the A4-034 retry-budget design question is recorded as reserved by PROD-Q (not shown in D-1..D-5)",
    ),
}
OPERATOR_DECISIONS = tuple((d[0], DECISION_CLASS[d[0]][0], *d[2:]) for d in OPERATOR_DECISIONS)

# F6: blockers whose owner was moved to "Operator" although the work is ordinary. Old value kept.
REOWN_R1 = {
    "EQOA-A4-025": (
        "{c} (register owner per the master matrix); the orchestrator role assigns the owner item",
        "The orchestrator assigns the CONFIG-X owner item (ordinary: no reserved class applies); the owner decides the tiers beyond intergrax/runtime and AMBIENT selection; accepting AMBIENT selection as a limitation would be a D-2 decision; an independent check binds the result.",
    ),
    "EQOA-A4-042": (
        "{c} (register owner per the master matrix); the orchestrator role assigns the package owner for intergrax/globals",
        "The orchestrator assigns the owner (ordinary); the owner decides the .env.example values; an independent check binds the result.",
    ),
    "EQOA-A4-047": (
        "{c} (register owner per the master matrix); the orchestrator role assigns the scenario-contract owner",
        "The orchestrator assigns the owner (ordinary); the owner files the declaration and the list; an independent check binds them.",
    ),
    "EQOA-A7-013": (
        "PDC-X owner D6 (register owner '{c}' per the master matrix); the orchestrator role assigns the record work",
        "The PDC-X D6 owner closes or rewords EDER-F-0192 and EDER-D-0111 and states the FRZ-SEC-04 and FRZ-TEN-11 impact (ordinary); the Operator is needed only if the impact moves to or from BLOCKS (D-2); an independent check binds it.",
    ),
    "EQOA-A8-020": (
        "{c} (register owners per the master matrix); the orchestrator role assigns the decision",
        "The Token Optimization owner decides whether tenant_id is part of the receipt identity (ordinary product design; D-4 only if a stated requirement changes) and delivers a change or a justification; an independent check binds it.",
    ),
    "WB08": (
        "orchestrator (role): assigns one owner item per module, no register owner exists for the 24 modules",
        "The orchestrator assigns per-module owner items (ordinary); each owner decides the fate of its module; excluding a module from scope would be D-4; an independent check binds the result.",
    ),
    "EQOA-A2-023": (
        "{c} (register owner per the master matrix) supplies the closure-record input; the orchestrator role designates an independent reviewer",
        "The orchestrator designates the reviewer (role independent-quality-auditor or reviewer; no reserved class applies); the review runs; a broad P0 scope run, if the reviewer needs one, is Operator-mode or CI (core Test budget).",
    ),
    "EQOA-A7-030": (
        "TOOL-LIFE-X and SKILL-X owners (register owner '{c}'); the orchestrator role routes the ordinary parts; Operator only for a go that needs an Operator-mode run",
        "The orchestrator routes SSOT-D3, F-03 and F-04 to their owners and designates a fresh auditor (ordinary); the Operator is needed only for a go that needs an Operator-mode run; the independent TOOL-LIFE-X and SKILL-X reviews of ECS-S5-34 bind the result.",
    ),
}

R1_FOLLOW_UP = (
    (
        "EQOA-A1-015",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md lines 553 and 2185; docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md line 407",
        "Replace '438 collected, 436 passed, 0 failed, 2 skipped, exit 0, 468.30s' by the corrected wording of DW2_A1-015_COUNT_REPRODUCTION.md ('Corrected wording'); whether 438 was exact needs a collection at 8b3db6763 (ECS-S6-01, Operator-mode)",
        "A docs contract test that the quoted figure matches the reproduced one",
        "PROD-Q stage owner",
    ),
    (
        "EQOA-A1-008",
        "docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md (SEMANTIC_OWNER cell of the 12 rows and a header note)",
        "Apply the table of DW2_A1-008_MATRIX_CORRECTION.md section 2; decide the three stages without a row (EBH-2E, EBH-2F-R1-R1, GOV-X1-GR10) and the identity of the '12 rows'",
        "A check that every stage of the stage-contribution table maps to a matrix row",
        "ARCH-FREEZE acceptance-matrix owner",
    ),
    (
        "EQOA-A7-003",
        "docs/project/maintainers/qualification/ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md",
        "Add the three ids of DW2_A7-003_CLOSED_WORLD_INVENTORY.md or exclude them with a reason; decide whether the DG-002 deferrals count as DEFERRED debt",
        "A check that every inventoried id is named or excluded",
        "ARCH-FREEZE owner",
    ),
    (
        "EQOA-A7-037",
        "tests/qualification/ebh_7/_ebh7_skip_disposition_register.py and its documentation mirror",
        "Add an owner field and the entries proposed per site in DW2_A7-037_SKIP_SITES.jsonl; decide whether skips outside EBH-7 need register rows",
        "Extend the register-coverage test (test_register_covers_every_routed_skip_path_in_gate_sources) to the new sites",
        "EBH-7 skip-register owner",
    ),
    (
        "EQOA-A2-031",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md (NPSC statements at lines 573, 574, 649, 708, 2238, 2239 at the DW1 base)",
        "Annotate or leave the 'allowlist FAIL retained' wording; the test now passes (27 passed, DW1 record)",
        "none beyond the existing NPSC-4.2 test file",
        "DUP-X owner",
    ),
    (
        "EQOA-A2-047 (blocker 2)",
        "CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md, the acceptance checklist, the matrix and the trace",
        "Correct the FRZ-CTL-01 wording; cite the 46 passed at the DW1 base",
        "A docs contract test for the wording if one exists",
        "ARCH-FREEZE owner",
    ),
    (
        "EQOA-A3-019",
        "docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md rows FRZ-HRN-01..08",
        "Add a pytest node id per HRN row. The matrix names plan nodes (PT-BA, PT-Q05, PT-Q06, PT-D10, PT-Q12, PT-Q13) and no file under tests/ carries those ids, so R1 could name no HRN node to run and ran none",
        "The named HRN nodes in one process at a pinned SHA",
        "ARCH-FREEZE evidence reconciliation owner",
    ),
    (
        "EQOA-A2-027",
        "an independent verdict file",
        "A verdict naming EQOA-A2-027 for the SKILL-X requalification; INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md (ACCEPTED at 91a3b0bad) does not name it, and a producer cannot verify its own work",
        "none",
        "orchestrator designates the verifier",
    ),
    (
        "EQOA-A3-011",
        "tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py",
        "Add a seeded negative: a fixture package containing a hasattr dispatch that the gate must flag",
        "test_vectorstore_package_has_no_hasattr_dispatch fails on the seeded fixture",
        "implementer role via the orchestrator",
    ),
    (
        "EQOA-A4-020",
        f"{CAMPAIGN}/ECS-S5-19",
        "The seeded negative control was delivered in DW1; what remains is the owner's decision that the ratified closed list of 59 modules is acceptable",
        "none",
        "Integrations owner (EBH-2F)",
    ),
    (
        "ECS-S5-07",
        "tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py",
        "Guard the five langchain-ollama cells with importorskip('langchain_core'); supersede the producer record by a lock-resolved uv run with the extras",
        "The file run with and without langchain_core",
        "T-IGX-051-D owner (as named by the W2 verdict)",
    ),
    (
        "ECS-S5-04, 05, 08, 11, 12",
        "the cited refusal tests (section 9)",
        "Run a revert-and-fail check per item and record it",
        "One seeded negative per item",
        "the owner named in each EVIDENCE.md, routed by the orchestrator",
    ),
    (
        "EQOA-A4-015",
        "step_kernel.py:118, uaep_step_bridge.py:260, context_manager.py:239, uaep_assemble.py:66, the classifier registry defaults, events/store.py:57, task_memory/store.py:54",
        "Decide per row: default production_mode False kept (justification) or propagated; the probe constants OBSERVED_KERNEL_SESSION_PRODUCTION_MODE and the classifier one still read False",
        "tests/unit/runtime/nexus/test_dw1_a4_015_production_mode_posture_probe.py updated per row",
        "Execution Engine owner; Governance owner for the two store rows",
    ),
    (
        "ECS-S5-13",
        "PostgreSQL schedule store contract tests (A-05)",
        "Run the contract tests on qualification infrastructure; independent verification of PR 1725",
        "the PostgreSQL contract tests",
        "orchestrator designates the verifier (infrastructure needs an Operator grant)",
    ),
)


def _key(r):
    return r.get("finding_id") or r.get("carried_id") or r.get("candidate_id") or r.get("work_area") or r["item"]


def apply_r1(rows):
    matrix = {
        json.loads(x)["original_id"]: json.loads(x)["canonical_owner"] for x in read(MATRIX).splitlines() if x.strip()
    }
    roles = read(ROLE_REGISTRY)
    for role in ("orchestrator", "implementer", "reviewer", "independent-quality-auditor"):
        need(f"\n  {role}:" in roles, f"role {role} not in {ROLE_REGISTRY}")
    by = {_key(r): r for r in rows}
    v2 = read(V2_VERDICT)
    need(REV_V2 in v2 and "PASS WITH FINDINGS" in v2, "INDEPENDENT_VERDICT_2.md is not the verdict bound to 4a143eb83")
    need("V2-3" in v2 and "V2-9" in v2, "INDEPENDENT_VERDICT_2.md lost V2-3 or V2-9")
    need(
        all(f in read(R0_VERDICT) for f in ("F1", "F2", "F3", "F4", "F5", "F6")),
        "INDEPENDENT_VERDICT.md lost a finding",
    )

    # F2/F3: merged since the dossier, and what a verdict covers
    for fid, name, absent in R1_VERDICT_ABSENT:
        need(absent not in read(name), f"{fid}: the verdict {name} names {absent}; it may cover the later work")
    need(
        "directory prefix" in read(f"{CAMPAIGN}/ECS-S5-21/V_AUD_INDEPENDENT_VERIFICATION.md"),
        "A2-049 verdict text moved",
    )
    need("test_rw_recovery_producer_identity" in v2, "INDEPENDENT_VERDICT_2.md does not name the S5-10 file")
    need(
        "def test_audit_ideal_30_4_production_capacity"
        in read("tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py"),
        "S5-08 node moved",
    )
    for key, entries in R1_MERGED.items():
        row = by[key]
        for m in entries:
            if m["record"].startswith("tests/"):
                need((ROOT / m["record"].split(" ")[0]).exists(), f"{key}: {m['record']} missing")
        row["merged_since_dossier"] = [*(row.get("merged_since_dossier") or []), *entries]
        if key in R1_CLOSURE_SCOPE:
            row["closure_scope"] = R1_CLOSURE_SCOPE[key]

    # F1: carried rows that merged work has changed
    dsn_dir = ROOT / "tests/qualification/dist_scale_x"
    guard = read("tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py")
    for name in (
        "test_no_worker_or_caller_passes_a_dsn_flag",
        "test_worker_fails_closed_without_dsn_and_does_not_echo_values",
    ):
        need(f"def {name}" in guard, f"DSN guard test {name} missing")
    helper = read("tests/qualification/dist_scale_x/_worker_dsn.py")
    need("def worker_env" in helper and "def require_worker_dsn" in helper, "DSN helper moved")
    leaks = [
        p.name
        for p in sorted(dsn_dir.glob("*.py"))
        if "--dsn" in p.read_text(encoding="utf-8") and p.name != "test_dist_scale_x_worker_dsn_not_in_argv.py"
    ]
    need(not leaks, f"a DSN flag is passed on a command line again: {leaks}")
    dsn = by["CF-DSN-IN-ARGV"]
    dsn["blocker_superseded_r1"] = {
        "owner": dsn["blocker"]["owner"],
        "required_input": dsn["blocker"]["required_input"],
        "reason": "PR 1709 removed the DSN from the process arguments; the secret-exposure decision is not needed once the cause is fixed.",
    }
    dsn["summary_before_r1"] = dsn["summary"]
    dsn["summary"] = (
        "Secret exposure candidate (a PostgreSQL DSN with a password in the worker process arguments): fixed by PR 1709 (4a143eb83). The workers read the DSN from the environment (tests/qualification/dist_scale_x/_worker_dsn.py: worker_env, require_worker_dsn); an AST test fails on any worker or caller that passes a DSN flag; no other file of the package passes one (checked at build)."
    )
    dsn["state"] = "CLOSED_WITH_RESIDUAL_BLOCKERS"
    dsn["fix_evidence"] = {
        "pr": 1709,
        "merge_commit": M1709,
        "code": "tests/qualification/dist_scale_x/_worker_dsn.py",
        "tests": [
            "tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py::test_no_worker_or_caller_passes_a_dsn_flag",
            "tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py::test_worker_fails_closed_without_dsn_and_does_not_echo_values",
        ],
        "run_by_r1": False,
    }
    dsn["blocker"] = {
        "owner": "an independent verifier designated by the orchestrator role",
        "required_input": "An independent verification of PR 1709 naming CF-DSN-IN-ARGV; none exists. R1 checked the code and the test by reading them, and did not run them.",
        "revision": M1709,
        "unblock_route": "The orchestrator designates a verifier; the verifier runs the two tests and checks the worker call sites.",
        "consuming_item": S7_07,
    }

    eng = read("intergrax/runtime/nexus/agents/agent_engine.py")
    need("is_routable(" in eng and "production_mode=self._production_mode" in eng, "engine guard moved")
    need(
        "async def test_engine_refuses_the_agent_at_execution_fail_closed"
        in read("tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py"),
        "engine guard test moved",
    )
    for t in (
        "tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py",
        "tests/unit/applications/test_ecs_x_posture_host_planner.py",
        "tests/unit/runtime/nexus/test_dw1_a4_015_production_mode_posture_probe.py",
    ):
        need((ROOT / t).exists(), f"{t} missing")
    nl = by["CF-NEXUSLOOP-POSTURE"]
    nl["blocker_superseded_r1"] = {
        "owner": nl["blocker"]["owner"],
        "required_input": nl["blocker"]["required_input"],
        "reason": "PRs 1708, 1715 and 1717 delivered the posture propagation; the guard before the engine is traced.",
    }
    nl["summary_before_r1"] = nl["summary"]
    nl["summary"] = (
        "Product defect candidate, confirmed by the DW1 verdict: NexusLoop built the planner and the retry engine without the production posture its router gets. Delivered by PRs 1708 (planner and retry selection), 1715 (handoff target selection) and 1717 (host planner). The guard before the engine is traced: agent_engine.py _resolve_agent refuses an agent when is_routable(..., production_mode=self._production_mode) is false (test_engine_refuses_the_agent_at_execution_fail_closed)."
    )
    nl["state"] = "CLOSED_WITH_RESIDUAL_BLOCKERS"
    nl["owning_item_status"] = (
        "delivered by PRs 1708, 1715 and 1717 (ECS-X-POSTURE, ECS-X-POSTURE-HANDOFF, ECS-X-POSTURE-HOST); no independent verification"
    )
    nl["fix_claimed"] = True
    nl["fix_evidence"] = {
        "prs": [1708, 1715, 1717],
        "merge_commits": [M1708, M1715, M1717],
        "tests": [
            "tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py",
            "tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py",
            "tests/unit/applications/test_ecs_x_posture_host_planner.py",
        ],
        "run_by_r1": False,
    }
    nl["merged_since_dossier"] = R1_MERGED["EQOA-A4-015"]
    nl["blocker"] = {
        "owner": "an independent verifier designated by the orchestrator role; Execution Engine owner for the A4-015 class-R rows",
        "required_input": "An independent verification of PRs 1708, 1715 and 1717 naming CF-NEXUSLOOP-POSTURE; none exists. The A4-015 class-R rows that still default production_mode to False (section 4.6) are not part of this row and stay with A4-015.",
        "revision": M1717,
        "unblock_route": "The orchestrator designates a verifier; the verifier runs the three test files; the A4-015 rows go to the Execution Engine owner.",
        "consuming_item": S7_07,
    }

    lp = by["CF-DW1-LOG-PATHS"]
    for p in sorted((ROOT / DOABLE).glob("*.log")) + sorted((ROOT / DOABLE).glob("*.jsonl")):
        need(not LOCAL_PATH.search(p.read_text(encoding="utf-8")), f"local path left in {p.name}")
    need(
        "Correction 2026-12-12 (ECS-S5-27-R1)" in read(f"{DOABLE}/DW1_RECORD.md"),
        "DW1_RECORD.md has no dated correction note",
    )
    lp["blocker_superseded_r1"] = {
        "owner": lp["blocker"]["owner"],
        "required_input": lp["blocker"]["required_input"],
        "reason": "The logs were sanitised and the record carries a dated correction note (ECS-S5-27-R1).",
    }
    lp["summary_before_r1"] = lp["summary"]
    lp["summary"] = (
        "Three DW1 logs held a local worktree path and the local user home although DW1_RECORD.md calls them sanitised; no secret was found. The paths were replaced by <worktree> and <user-home>; DW1_RECORD.md has a dated correction note naming the base revision 6e0837090 (the logs carry no revision of their own); the DW1 verdict quotes the old paths and was not edited. The build fails if any .log or .jsonl file under doable_work/ holds a local drive path or user home."
    )
    lp["state"] = "CLOSED"
    lp["closure_basis"] = "deterministic builder check (no independent verdict; evidence hygiene only)"
    lp["blocker"] = None

    s36 = by["CF-S5-36-BLOCKERS"]
    a5 = read(f"{CAMPAIGN}/ECS-S5-36/A5_007_EXACT_BLOCKERS.md")
    for b in ("B1", "B2", "B3", "B4", "B5", "B6"):
        need(f"| {b} |" in a5, f"{b} not in A5_007_EXACT_BLOCKERS.md")
    s36["blocker_superseded_r1"] = {
        "owner": s36["blocker"]["owner"],
        "required_input": s36["blocker"]["required_input"],
        "reason": "The claim 'B3 to B5 have no owner and B6 is not covered' is partly wrong: the record names an owner item for each of B1 to B6; only B4 (a separate verifier) and B5 (roadmap owner) name no task.",
    }
    s36["summary_before_r1"] = s36["summary"]
    s36["summary"] = (
        "ECS-S5-36 blockers B1 to B6 (A5_007_EXACT_BLOCKERS.md). Owner items named by the record: B1 ECS-S5-30 (classification) and ECS-S5-31 (replays and binding); B2 ECS-S5-30, then ECS-S5-31 or ECS-S6-01 per class; B3 ECS-S6-01 and the ARCH-FREEZE FCS owner; B4 a separate verifier after B1 to B3 (no task named); B5 the roadmap owner, after B1 (no task named); B6 ECS-S5-30 or the gate owner. No brief file of ECS-S5-30, ECS-S5-31 or ECS-S6-01 exists in the repository, and the specification blocks of those tasks do not mention B1 to B6."
    )
    s36["blocker"] = {
        "owner": "orchestrator (role in role_registry.yaml)",
        "required_input": "The orchestrator carries B1 to B6 (table above) and the A2-030 parts into the briefs of ECS-S5-30, ECS-S5-31 and ECS-S6-01, and names a task for B4 (verifier) and B5 (roadmap text). The briefs are not repository files, so this cannot be shown in git; the missing input is the briefs and the two task names.",
        "revision": R1_BASE,
        "unblock_route": "The orchestrator writes the briefs and names the two tasks; the items then answer B1 to B6; an independent check binds the result.",
        "consuming_item": "ECS-S6-01",
    }
    s36["table"] = {
        "B1": "ECS-S5-30 and ECS-S5-31",
        "B2": "ECS-S5-30, then ECS-S5-31 or ECS-S6-01 per class",
        "B3": "ECS-S6-01 and the ARCH-FREEZE FCS owner",
        "B4": "a separate verifier after B1 to B3 (no task named)",
        "B5": "roadmap owner after B1 (no task named)",
        "B6": "ECS-S5-30 or the gate owner",
    }

    # F4: negative-test evidence of closed W2 items and A3-011
    for item, (text, paths) in W2_NEG_R1.items():
        for p in paths:
            need((ROOT / p).exists(), f"{item}: {p} missing")
        r = by[item]
        r["negative_test_evidence_recorded"] = r["negative_test_evidence"]
        r["negative_test_evidence"] = text
        r["negative_test_gap"] = True
        r["negative_test_files"] = list(paths)
    for item, text in W2_NEG_VERDICT2.items():
        r = by[item]
        r["negative_test_evidence_recorded"] = r["negative_test_evidence"]
        r["negative_test_evidence"] = f"{r['negative_test_evidence']}. {text}"
    need(
        by["ECS-S5-07"]["state"] == "CLOSED" and "Exact blocker" not in by["ECS-S5-07"]["open"],
        "ECS-S5-07 still contradicts itself",
    )
    a311 = by["EQOA-A3-011"]
    need(
        "test_vectorstore_package_has_no_hasattr_dispatch" in read(f"{CAMPAIGN}/ECS-S5-19/COR_DRV_CLS_RECORD.md"),
        "A3-011 gate test not in the COR record",
    )
    a311["negative_test_gap"] = (
        "The proof is a real-tree AST gate (tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py); no seeded negative exists. The row stays CLOSED on the verdict; the gap is follow-up work (section 11)."
    )

    # A4-020: the seeded negative is delivered; only the owner call remains
    a420 = by["EQOA-A4-020"]
    a420["blocker"] = {
        **a420["blocker"],
        "required_input": "The owner decision that the ratified closed list of 59 modules is acceptable (and whether the missing driver check is wanted). The seeded negative control was delivered and verified in DW1; it is not what remains.",
        "unblock_route": "The orchestrator routes the decision to the Integrations owner (EBH-2F); an independent check binds it.",
    }

    # F6 and F5: ordinary owner work and owner resolution
    for k, (owner, route) in REOWN_R1.items():
        r = by[k]
        c = matrix.get(k, "")
        r["blocker_superseded_r1"] = {
            "owner": r["blocker"]["owner"],
            "required_input": r["blocker"]["required_input"],
            "reason": "INDEPENDENT_VERDICT.md F5/F6: ordinary owner work was moved to the Operator; no reserved class of specification 1.7 applies.",
        }
        r["blocker"] = {**r["blocker"], "owner": owner.format(c=c), "unblock_route": route}
    for r in rows:
        b = r.get("blocker")
        if not b:
            continue
        if b["owner"] in GENERIC_OWNERS:
            b["owner"] = GENERIC_OWNERS[b["owner"]]
        elif b["owner"] in ("EBH-7 owner", "HARNESS-W4 owner") and r["kind"] == "finding":
            b["owner"] = f"{b['owner']} (register owner per the master matrix: {matrix[r['finding_id']]})"
        res = resolve_owner(b["owner"])
        need(res is not None, f"{_key(r)}: owner not resolvable: {b['owner']}")
        r["owner_resolution"] = {
            "atoms": res,
            "register_owner": matrix.get(r.get("finding_id", ""), None),
            "assigned_by": ASSIGNED_BY,
            "named_person_or_session": "none recorded",
        }
        if r["kind"] == "finding":
            need(r["owner_resolution"]["register_owner"], f"{_key(r)}: no register owner in the master matrix")
    need(not unresolved_owners(rows), "unresolved owners")
    return rows


def settled_counts(rows):
    f = [r for r in rows if r["kind"] == "finding"]
    wb = [r for r in rows if r["kind"] == "work_area"]
    return {
        "findings_total": len(f),
        "findings_closed": sum(r["state"] == "CLOSED" for r in f),
        "findings_closed_with_residual_blockers": sum(r["state"] == "CLOSED_WITH_RESIDUAL_BLOCKERS" for r in f),
        "findings_exact_blocker": sum(r["state"] == "EXACT_BLOCKER" for r in f),
        "areas_total": len(wb),
        "areas_closed": sum(r["state"] == "CLOSED" for r in wb),
        "areas_not_closed": sum(r["state"] != "CLOSED" for r in wb),
    }


def counts_statement(c):
    return (
        f"Of {c['areas_total']} work areas {c['areas_closed']} are closed and {c['areas_not_closed']} are not. "
        f"Of {c['findings_total']} findings {c['findings_closed']} are fully settled (disposition and an independent verdict that covers it), "
        f"{c['findings_closed_with_residual_blockers']} are settled with a residual exact blocker, and {c['findings_exact_blocker']} are exact blockers (no disposition). "
        "Naming an exact blocker is accounting, not closure: this campaign is not closed on that basis."
    )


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
        "settled": settled_counts(rows),
        "decision_classes": dict(sorted(collections.Counter(d[1] for d in OPERATOR_DECISIONS).items())),
        "owner_atoms_unresolved": len(unresolved_owners(rows)),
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
        f"- **Settled versus blocked (R1, base `{R1_BASE[:9]}`):** {counts_statement(summ['settled'])}",
        f"- Refresh against development at `{REFRESH_BASE[:9]}`: rows whose facts changed are listed in sections 4.4 and 4.5. R1 (ECS-S5-27-R1, base `{R1_BASE[:9]}`) changed the state of CF-DSN-IN-ARGV and CF-NEXUSLOOP-POSTURE (EXACT_BLOCKER to CLOSED_WITH_RESIDUAL_BLOCKERS) and CF-DW1-LOG-PATHS (EXACT_BLOCKER to CLOSED); no finding row of the 51 changed state. Operator decisions are in section 3.2, ordinary owner work in 3.3.",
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
        "### 3.2 Decisions only the Operator can take (reserved) and mixed entries",
        "",
        "Named, not taken. Each entry has a class: reserved (a D-1..D-5 class of specification 1.7 or the core Reserved list applies, the basis is stated) or mixed (part reserved, part ordinary). Ordinary owner work is not listed here; see 3.3.",
        "",
        "| Decision | Kind | Rows | Question | Options already recorded | Consequence |",
        "|---|---|---|---|---|---|",
    ]
    for did, kind, ids, q, o, c in OPERATOR_DECISIONS:
        if kind != "ordinary":
            L.append(
                f"| {md_cell(did)} | {kind}: {md_cell(DECISION_CLASS[did][1])} | {', '.join(ids)} | {md_cell(q)} | {md_cell(o)} | {md_cell(c)} |"
            )
    L += [
        "",
        "### 3.3 Ordinary owner work (not an Operator decision)",
        "",
        "INDEPENDENT_VERDICT.md F6 judged these as ordinary. Each was checked against the reserved classes; the condition under which it would become reserved is stated. The blocker owner is the register owner plus the orchestrator role as assigner; the earlier value is kept in section 4.5.",
        "",
        "| Entry | Rows | Why ordinary, and when reserved | Question | Options already recorded |",
        "|---|---|---|---|---|",
    ]
    for did, kind, ids, q, o, c in OPERATOR_DECISIONS:
        if kind == "ordinary":
            L.append(
                f"| {md_cell(did)} | {', '.join(ids)} | {md_cell(DECISION_CLASS[did][1])} | {md_cell(q)} | {md_cell(o)} |"
            )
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
        if b is None:
            L.append(
                f"| {r['carried_id']} ({r['state']}) | {md_cell(r['summary'])} | - | none: {md_cell(r.get('closure_basis', ''))} | - |"
            )
            continue
        tag = "" if r["state"] == "EXACT_BLOCKER" else f" ({r['state']})"
        L.append(
            f"| {r['carried_id']}{tag} | {md_cell(r['summary'])} | {md_cell(b['owner'])} | {md_cell(b['required_input'])} | {b['consuming_item']} |"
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
        "### 4.4 Merged since the dossier was built (#1692, #1704, #1693, R1 additions)",
        "",
        "No finding row of the 51 is promoted by it. An independent verdict is named for each item; where there is none the work is producer work and is never presented as covered by an earlier verdict. R1 method: the cited test files of the closed W2 items were compared with git history since 6e0837090 (only the S5-08 and S5-10 files changed); for findings, the COR additions and the merged posture, tenant and A-07 work were checked. A change to a file that no record cites is not detected by this method.",
        "",
        "| Row | PR and merge commit | Delivered | Independent verdict | Effect |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        for m in r.get("merged_since_dossier") or []:
            key = _key(r)
            L.append(
                f"| {key} | #{m['pr']} `{m['merge_commit'][:9]}` | {md_cell(m['delivered'])} | {md_cell(m['independent_verdict'])} | {md_cell(m['effect'])} |"
            )
    L.append(
        f"| EQOA-A2-030 part c | #1693 `{MERGE_1693}` | Replay-X rerun at 1bcf93b91 (six files, plus compat-x: 204 passed in the verifier's run). | ECS-S2-01 REPIN_2_INDEPENDENT_VERDICT.md: FAIL (COMPAT-X gates red; not caused by the PR) | State stays EXACT_BLOCKER; see the part c row of 3.1. |"
    )
    L += [
        "",
        "Closure scope (what the verdict does and does not cover):",
        "",
    ]
    L += [f"- {r['finding_id']}: {md_cell(r['closure_scope'])}" for r in f if r.get("closure_scope")]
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
        if r.get("blocker_superseded_r1"):
            e = r["blocker_superseded_r1"]
            new = md_cell(r["blocker"]["owner"]) if r["blocker"] else "no blocker"
            L.append(
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])} | {new} | {md_cell(e['reason'])} |"
            )
        for e in r.get("superseded") or []:
            L.append(
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])}; route: {md_cell(e['unblock_route'])}; open: {md_cell(e['open'])} | {md_cell(r['blocker']['owner'])} | {md_cell(e['reason'])} |"
            )
    L += [
        "",
        "### 4.6 CF-NEXUSLOOP-POSTURE and ECS-S5-19-C01 at the refresh",
        "",
        f"- CF-NEXUSLOOP-POSTURE: PRs 1708 (`{M1708[:9]}`), 1715 (`{M1715[:9]}`) and 1717 (`{M1717[:9]}`) delivered the posture propagation; the engine refusal is traced (agent_engine.py, test_engine_refuses_the_agent_at_execution_fail_closed). The row is CLOSED_WITH_RESIDUAL_BLOCKERS: no independent verification exists and R1 did not run the product tests.",
        "- EQOA-A4-015 stays an exact blocker. Class-R rows still open at the R1 base (production_mode default False, checked in code): rows 16 and 19 (step_kernel.py:118, uaep_step_bridge.py:260), 20 and 21 (context_manager.py:239, uaep_assemble.py:66), 37 and 38 (classifier defaults), 8 and 46 (events/store.py:57, task_memory/store.py:54), registry defaults 33 and 41. PRs 1708, 1715 and 1717 narrowed the finding; they did not settle all of it.",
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
        "- EQOA-A4-042, EQOA-A2-049 and EQOA-A6-007 (COR additions #1508, #1522, #1534) contain producer work done after the area verdicts; those verdicts do not cover it (section 4.4, closure scope). The S5-08 test file change of #1658 is not covered by the W2 verdict either. R1 re-ran the S5-08 node and the S5-10 file once: 3 passed (producer re-run, not independent).",
        "- R1 did not run the product tests of PRs 1708, 1709, 1715 and 1717; their closure-with-residual states rest on reading code and tests. The negative-test counts of section 9 are grep counts, not runs.",
        "- ECS-S5-13 residua merged by #1692 (ab8f14013) are covered by INDEPENDENT_VERDICT_2.md (PASS WITH FINDINGS at 4a143eb83); PR 1725 (b1d6fa20b, A-07 for LKW) has no independent verification; E4 and E5 are open. Not claimed as closed.",
        "- The AFS-W2-09 tenant record (#1704) has no verdict file in the repository; it narrows evidence on five rows and closes none.",
        "- This dossier itself has no independent verdict yet; until it has one ECS-S5-27 is not accepted.",
        "- Absence of a defect is not claimed where the verdict is CONFIRMED_SCOPED: the scope is the one in the verdict file.",
        "- No qualification status is changed here. Unresolved exact blockers are settled in ECS-S7-07 or consumed by ECS-S6-01 as listed.",
        "",
        "## 6.1 Correction of the ECS-S5-07 contradiction",
        "",
        "ECS-S5-07 is CLOSED. The W2 verdict (MET at 6e0837090) invalidated the recorded blocker, and the row now says so: no blocker, a low test-only residual (the langchain-ollama cells need an importorskip and a lock-resolved run). A CLOSED row with exact-blocker wording is refused by the test.",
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
        "| Item | W2 | Producer record | Independent verdict | State | Record revision | Negative-test evidence (GAP = no seeded negative recorded) | Open |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in [x for x in rows if x["kind"] == "w2_item"]:
        L.append(
            f"| {r['item']} | {r['w2_id']} | {r['producer_record_result']} | {r['result']} | {r['state']} | `{r['revision'][:9]}` | {'GAP: ' if r.get('negative_test_gap') else ''}{md_cell(r['negative_test_evidence'])} | {md_cell(r['open'])} |"
        )
    L += [
        "",
        "## 10. Owner resolution",
        "",
        "Every blocker owner label resolves to a role, a task, a reserved authority or a register owner. No record names a person or a session; `assigned_by` states who assigns the work. A label that does not resolve fails the build.",
        "",
        "| Row | Label | Kind | Resolves to | Register owner (matrix) |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        o = r.get("owner_resolution")
        if o:
            for a in o["atoms"]:
                L.append(
                    f"| {_key(r)} | {md_cell(a['label'])} | {a['kind']} | {md_cell(a['resolves_to'])} | {md_cell(o['register_owner'] or '-')} |"
                )
    L += [
        "",
        f"Assigner: {ASSIGNED_BY}. Named person or session: none recorded.",
        "",
        "## 11. Follow-up work outside the scope of this record",
        "",
        "Not done here (product code, plans, registers and tests of other items are outside the write scope). Each entry is finding, file, change, test and owner.",
        "",
        "| Row | File | Change | Test | Owner |",
        "|---|---|---|---|---|",
    ]
    L += [f"| {a} | {md_cell(b)} | {md_cell(c)} | {md_cell(d)} | {md_cell(e)} |" for a, b, c, d, e in R1_FOLLOW_UP]
    L += [
        "",
        "## 12. Findings",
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
