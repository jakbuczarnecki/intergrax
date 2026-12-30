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
OUT_OWNERS = HERE.parent / "ECS-S5-22" / "MODULE_OWNERS.md"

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
    "No audit record for commit 324ad07d6 and no relabel by the owner of the roadmap claim at line 2020 (debt-register id EDER-F-0029).",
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
        "Security decision on candidate ECS-S5-19-C01 (intergrax/runtime/execution/context_engine_resolver.py:42 importlib.import_module without a guard): option 1 a guard, option 2 an accepted-risk record.",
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
    residual="N-D3-1 (the LLM adapters owner is not named in any record) is a separate claim, not part of this finding.",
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
    (
        "applications/lab_application/serving/fastapi_router.py",
        27,
        'tenant_id: str = Field(min_length=1, pattern=r"\\S")',
    ),
    (
        "applications/intergrax_assistant_application/serving/fastapi_router.py",
        19,
        'tenant_id: str = Field(min_length=1, pattern=r"\\S")',
    ),
    (
        "applications/poc_template_application/serving/fastapi_router.py",
        19,
        'tenant_id: str = Field(min_length=1, pattern=r"\\S")',
    ),
    ("applications/lab_application/host/tool_wiring.py", 106, 'host_tenant_id = (tenant_id or "").strip()'),
    ("applications/lab_application/mcp/server.py", 35, 'default_tenant_id=""'),
)
C01_SITE = ("intergrax/runtime/execution/context_engine_resolver.py", 42, "importlib.import_module(module_path)")

# CF-NEXUSLOOP-POSTURE: owning item (order of the refresh; there is no ECS-X-POSTURE record in the repository).
POSTURE_OWNING_ITEM = "ECS-X-POSTURE"

# Decisions only the Operator can take. Options are the ones recorded in the sources, none is chosen here.
OPERATOR_DECISIONS = (
    (
        "OD-031",
        "Operator only",
        ("EQOA-A4-031",),
        "Transcribed as (AF-PKG2-D01 of ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md, option (a): a strict or production UAEPExecutor raises UAEPBlockedError when the context engine or the LLM adapter is missing; the laboratory posture keeps the skip). The register row says it is a transcription of the Operator chat order of 2026-12-13, relayed by the orchestrator, not Operator-written. PR 1781 (09cba1adb) delivered the change. Is the transcription enough authority, and is the delivery correct?",
        "No new option. The Operator confirms AF-PKG2-D01 as transcribed, or amends it. Verdict 4 (PR 1816) read the diff of PR 1781 and ran tests/unit/agents/test_uaep_executor_context_assembly_posture.py with a red control (3 failed, 1 passed): the code part is verified.",
        "DECIDED by OPD-134 (2026-12-26): confirmed; A4-031 is CLOSED (section 4.10).",
    ),
    (
        "D-3",
        "Operator only",
        ("EQOA-A4-040",),
        "Transcribed as (AF-PKG2-D02, option (b): a rule per entrypoint class plus a count gate; the classification counts eight direct serving sites (7 uvicorn.run call sites in intergrax/ and applications/ plus one template string in intergrax/scaffold/new_application.py; verdict 4, V4-3); strict-production paths adopt the hosted serving pattern; development and example serving is a documented limitation). The register row is a transcription relayed by the orchestrator, not Operator-written. PR 1780 (3b0c8e485) delivered the classification (AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md), the strict-serving refusal and a gate. Is the transcription enough authority, and is the delivery correct?",
        "No new option. The Operator confirms AF-PKG2-D02 as transcribed, or amends it. Verdict 4 (PR 1816) read the diff of PR 1780 and ran tests/unit/architecture/test_afs_w3_23_serving_classification.py with a red control (3 failed, 11 passed): the code part is verified.",
        "DECIDED by OPD-135 (2026-12-26): confirmed; A4-040 is CLOSED (section 4.10).",
    ),
    (
        "D-07",
        "Operator only",
        ("EQOA-A2-027",),
        "Confirm AF-PKG2-D07 as transcribed (option (b): the residual is accepted; the known miss is the detector scope of NT-04b in tests/qualification/tenant_x/_r1_silent_substitution.py for EQOA-A2-027 and of NT-07 in tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py for EQOA-A2-049; neither detector is widened and no fixer ticket is opened)? The register row is a transcription relayed by the orchestrator, not Operator-written.",
        "No new option. The Operator confirms the transcription or amends it (the other option is a fixer ticket, ordinary work).",
        "The A2-049 part is DECIDED by OPD-136 (2026-12-26; section 4.10). OPD-136 does not state the A2-027 (NT-04b) part; A2-027 stays an exact blocker, also for the SKILL-X requalification.",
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
        "importlib.import_module without a guard at context_engine_resolver.py:42 (security; unchanged at the refresh base).",
        "Option 1: a guard (product change with a negative test). Option 2: an accepted-risk record.",
        "A4-007 keeps its residual blocker until decided.",
    ),
    (
        "A4-025",
        "Operator only",
        ("EQOA-A4-025",),
        "Owner assigned by the orchestrator on 2026-12-13 (CONFIG-X surface owner, module intergrax/globals). Open for the owner: is classification without removal acceptable for the tiers other than intergrax/runtime and for AMBIENT selection from process env?",
        "The CONFIG-X owner decides the two questions (ordinary); accepting AMBIENT selection as a limitation would be a D-2 record.",
        "Other tiers stay unclassified.",
    ),
    (
        "A4-042",
        "Operator only",
        ("EQOA-A4-042",),
        "Owner assigned by the orchestrator on 2026-12-13 (CONFIG-X surface owner, module intergrax/globals). Open for the owner: the residual .env.example values.",
        "The CONFIG-X owner documents the .env.example values (ordinary).",
        "The residual stays open.",
    ),
    (
        "A4-015",
        "Operator only",
        ("EQOA-A4-015",),
        "Rows 8 (intergrax/runtime/events/store.py:57) and 46 (intergrax/runtime/task_memory/store.py:54): an ambient environment variable can still choose the persistence path in the STRICT profile. Keep it, or require an explicit path?",
        "Option A: keep and document as an accepted non-strict path (consequence: ambient environment can redirect strict persistence). Option B: require an explicit path in the STRICT profile and refuse otherwise (consequence: every STRICT host and scenario baseline must supply paths; a requirement change). Recommendation of N2: B, delivered as its own item with the host list.",
        "Rows 8 and 46 stay open; the other 10 rows are settled or pinned (N2, verified by N2-V).",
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
        "Owner assigned by the orchestrator on 2026-12-13 (scenario contracts owner). Open for the owner: declare ownership and list the scenario-facing contract types.",
        "The scenario contracts owner declares ownership and lists the contract types (classes, not module names).",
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
        "Per module for 24 unreachable modules (intergrax.memory 18, intergrax.runtime.context 3, intergrax.context 2, intergrax.runtime.context_lifecycle 1): 20 have an owner label in the master matrix (Memory domain owner 18, Context Engineering owner 2; ECS-S5-22/MODULE_OWNERS.md, with the source of each). Which owner takes the other four (intergrax.runtime.context.citation_chain, context_drift_monitor, context_golden_harness; intergrax.runtime.context_lifecycle.default_ucl_reference_reader), which no tracked source places? Then: what is the fate of each module?",
        "Owner of the four: the Context Engineering owner (the package name and the tier-inferred domain of COR_DRV_CLS_RECORD.md) or the owner of UNIFIED_CONTEXT_LIFECYCLE (EAC-DOM-017, no owner named). Fate: dormant-retire, dormant-keep-documented, wire-into-production, dynamic-or-test-only-by-design.",
        "The 24 modules stay an upper-bound reachability claim, not dormancy; the 20 named owners need no decision to start.",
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
        "The reviewer is designated (the DW3 session, role independent-quality-auditor, 2026-12-13) and the closure-record audit is delivered (DW3, CONFIRMED_SCOPED). What remains: the full tests/qualification/prod_q run at the ECS-S6-01 joint revision, in Operator mode or in CI.",
        "IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/qualification/prod_q -q (log under .tmp/session/ecs-s6-01/), or a CI run of the same scope.",
        "Without the full run the P0 scope claim stays unproven and the row stays blocked.",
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
            "summary": "intergrax/runtime/execution/context_engine_resolver.py:42 importlib.import_module without a guard; routed blocked.",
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
    return apply_r5(apply_r4(apply_r3(apply_r2(apply_r1(rows)))))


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
            "ECS-X-PRODV/INDEPENDENT_VERDICT.md (PR 1735, ACCEPTED WITH FINDINGS) covers b1d6fa20b; INDEPENDENT_VERDICT_2.md (4a143eb83) predates PR 1725 and says A-07 was partly met",
            "No state change: E4 and E5 stay open on the Operator; R1 (PR 1739) corrected LKW-2 and LKW-3 (section 4.7).",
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
    "Memory domain owner",
    "Context Engineering owner",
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
                            "resolves_to": f"{pre} as named in the master finding matrix or the register: a program label, not an actor in {ROLE_REGISTRY} (roles: orchestrator, implementer, reviewer, independent-quality-auditor); the orchestrator assigns the work to the implementer role; no record names a person or session",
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
    "D-07": ("reserved", "D-2 accepted limitation of a finding (known detector miss, AF-PKG2-D07)"),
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
    "WB08": (
        "ordinary",
        "per-module fate is the module owner's (ordinary); the owner of four modules is named in no tracked source, so the Operator names it; reserved (D-4) only if a module is excluded from scope",
    ),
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
        "mixed",
        "the reviewer is designated (orchestrator work, done); the remaining full prod_q run is a broad run, Operator-mode or CI (core Test budget)",
    ),
    "A4-015": (
        "mixed",
        "which owner closes rows 8 and 46 is ordinary; option B (an explicit path required in the STRICT profile) is a requirement change (D-4); option A keeps an accepted non-strict path (D-2)",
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
        "Memory domain owner (18 modules); Context Engineering owner (2 modules); Operator (4 modules with no named owner)",
        "Each named owner decides the fate of its modules (ordinary); the Operator names the owner of the other four; excluding a module from scope would be D-4; an independent check binds the result.",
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

# R2: entries whose work was delivered or narrowed after R1 (N1 #1733, N2 #1734, DW3 #1768). Same shape.
R2_FOLLOW_UP = {
    "EQOA-A2-031": (
        "EQOA-A2-031",
        "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md (lines 575, 576, 651, 710, 2240, 2241 at 95d52d254)",
        "The DUP-X owner accepts or rejects the annotation proposed by DW3; the allowlist test passes at 95d52d254 (27 passed)",
        "none beyond the existing NPSC-4.2 test file",
        "DUP-X owner",
    ),
    "EQOA-A3-019": (
        "EQOA-A3-019",
        "docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md rows FRZ-HRN-01..08",
        "Per row (DW3 at 95d52d254): HRN-01, 02, 07 need a node map or a recorded non-test basis (ARCH-FREEZE owner); HRN-03 needs a fix or reclassification of the red chunker test (RAG and PLUG-X owners); HRN-08 needs a PDC-X decision on row U and CE-02; HRN-04..06 need a run with fastmcp and celery",
        "The HRN nodes once a map exists, in one process at a pinned SHA",
        "ARCH-FREEZE evidence reconciliation owner; RAG and PLUG-X owners; PDC-X owner",
    ),
    "EQOA-A2-027": (
        "EQOA-A2-027",
        "ECS-S5-34 B3 inventory run",
        "Run the SKILL-X inventory once at the ECS-S6-01 joint revision; the independence input (INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md) is in the repository",
        "none",
        "ECS-S6-01 executor (orchestrator role)",
    ),
    "EQOA-A3-011": (
        "EQOA-A3-011",
        "tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py",
        "Delivered by N1 (PR 1733) and confirmed by DW3 (PR 1768, red control repeated at 95d52d254); nothing remains",
        "test_vectorstore_package_has_no_hasattr_dispatch fails on the seeded fixture",
        "none",
    ),
    "ECS-S5-07": (
        "ECS-S5-07",
        "tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py",
        "The importorskip guard was delivered by N1 (PR 1733); DW3 reproduced the module-absent side (5 skips). Remaining: one run with an interpreter that has langchain_core",
        "The file run with langchain_core present (65 passed in the producer run)",
        "verifier of the next refresh",
    ),
    "ECS-S5-04, 05, 08, 11, 12": (
        "ECS-S5-04, 05, 08, 11, 12",
        "the cited refusal tests (section 9)",
        "N1 (PR 1733) recorded the revert-and-fail controls; DW3 repeated them for 04, 08 and 12 (CONFIRMED). For 05 and 11 the revert control was not repeated (CONFIRMED_SCOPED)",
        "One repeated red control each for ECS-S5-05 and ECS-S5-11",
        "verifier of the next refresh",
    ),
    "EQOA-A4-015": (
        "EQOA-A4-015",
        "intergrax/runtime/events/store.py:57, intergrax/runtime/task_memory/store.py:54",
        "N2 (PR 1734, verified by PR 1746) settled the other rows; for rows 8 and 46 choose option A (keep, document) or option B (explicit path required in the STRICT profile; recommended by N2)",
        "For option B: negative tests for the refusal and the host list",
        "Governance owner",
    ),
    "ECS-S5-13": (
        "ECS-S5-13",
        "PostgreSQL schedule store contract tests (A-05)",
        "Run the contract tests on qualification infrastructure; PR 1725 is covered by the PRODV verdict (PR 1735) and R1 (PR 1739); decisions E4 and E5",
        "the PostgreSQL contract tests",
        "Operator (infrastructure grant, E4, E5)",
    ),
}
R1_FOLLOW_UP = tuple(R2_FOLLOW_UP.get(e[0], e) for e in R1_FOLLOW_UP)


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
        "test_no_worker_or_caller_passes_a_dsn_in_argv",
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
            "tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py::test_no_worker_or_caller_passes_a_dsn_in_argv",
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
    return resolve_all(rows, matrix)


def resolve_all(rows, matrix):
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


# ======================================================================================
# ECS-S5-27-R2: answers INDEPENDENT_VERDICT_2.md (V2-1..V2-10) and folds in the merges up to R2_BASE.
# No state is changed: a state moves only when an independent verdict in the repository supports it.
# Every run quoted here is the run of the cited verdict file; R2 ran no product test.
# ======================================================================================
R2_BASE = "b3896bc050bf0183f0df432b8b1db65825550501"
DW3_DIR = f"{CAMPAIGN}/ECS-S5-27/followup_dw3"
DW3_REV = "95d52d25491897d35192b83449efb4b1b38cff2c"
ASSIGNED_2026_12_13 = "assigned by the orchestrator on 2026-12-13"
M1733 = "8b223565c3ef5483e9a2ff6a46c7e5a48ce94921"
M1734 = "4d3accabf33443598ca18034ebb552ca86145bee"
M1735 = "2695eac3a3176527a4cf44c946bf46b96463a794"
M1739 = "204e16d624a5dfefa31dd89bfb6f75127f64ce0c"
M1746 = "9d2eccada9e7379adeae63eebca9c98e3906e004"
M1751 = "a546763ac4f94223ba752bfe156783f85f2717b8"
M1760 = "35c2be9b85920d962f818106da55dcdf4cfbd3df"
M1764 = "abe5e85afc7c00070da2d39d469d6832adc6b7b9"
M1768 = "1ea0cd96289da9aaca6f7c3a59909991ff3e0de5"
M1769 = "8cdddbb7af96c24989f90ea67582b73faf13df48"
PRODV_VERDICT = f"{CAMPAIGN}/ECS-X-PRODV/INDEPENDENT_VERDICT.md"
N1_RECORD = f"{CAMPAIGN}/ECS-S5-27/followup_n1/FOLLOWUP_N1_RECORD.md"
N2_RECORD = f"{CAMPAIGN}/ECS-S5-27/followup_n2/ECS_S5_27_N2_A4_015_ROW_RECORD.md"
N2_VERDICT = f"{CAMPAIGN}/ECS-S5-27/followup_n2/INDEPENDENT_VERDICT.md"
DW3_VERIFICATION = f"{DW3_DIR}/DW3_INDEPENDENT_VERIFICATION.md"
DW3_RESULTS = f"{DW3_DIR}/DW3_RESULTS.jsonl"
DISPOSITION_WB08 = f"{CAMPAIGN}/ECS-S5-22/DISPOSITION_RECORD.md"
# V2-8: the quotation of already sanitised paths in a verdict file is not edited by a record builder.
MD_SCAN_ALLOWED = {
    "DW1_INDEPENDENT_VERDICT.md": "verdict file; quotes the local paths it found in the unsanitised logs"
}

# DW3 result id -> row key; the expected result is checked against DW3_RESULTS.jsonl.
DW3_ROWS = {
    "N1-A3-011": ("EQOA-A3-011", "CONFIRMED"),
    "N1-ECS-S5-04": ("ECS-S5-04", "CONFIRMED"),
    "N1-ECS-S5-05": ("ECS-S5-05", "CONFIRMED_SCOPED"),
    "N1-ECS-S5-07": ("ECS-S5-07", "CONFIRMED_SCOPED"),
    "N1-ECS-S5-08": ("ECS-S5-08", "CONFIRMED"),
    "N1-ECS-S5-11": ("ECS-S5-11", "CONFIRMED_SCOPED"),
    "N1-ECS-S5-12": ("ECS-S5-12", "CONFIRMED"),
    "A4-042": ("EQOA-A4-042", "CONFIRMED"),
    "A5-002": ("EQOA-A5-002", "CONFIRMED_SCOPED"),
    "A2-049": ("EQOA-A2-049", "CONFIRMED"),
    "A6-007": ("EQOA-A6-007", "CONFIRMED_SCOPED"),
}
DW3_ROW_GROUPS = {
    "EQOA-A3-019": ("A3-019", "CONFIRMED_SCOPED"),
    "EQOA-A2-043": ("A2-043", "CONFIRMED_SCOPED"),
    "EQOA-A2-027": ("A2-027", "CONFIRMED_SCOPED"),
    "EQOA-A2-023": ("A2-023", "CONFIRMED_SCOPED"),
    "EQOA-A2-031": ("A2-031", "CONFIRMED_SCOPED"),
}
HRN_TEXT = (
    "HRN-01 and HRN-02: STILL BLOCKED (no row-to-node map for INV-1..34 and for the A-Z audit; owner ARCH-FREEZE evidence reconciliation, with HARNESS-FINAL). "
    "HRN-07: STILL BLOCKED (a test or a recorded non-test basis is missing; owner ARCH-FREEZE evidence reconciliation). "
    "HRN-03: did NOT hold as a full pass: one red node, pre-existing, tests/unit/rag/test_rag_plugin_discovery.py::test_external_chunker_entry_point_flows_through_ingest_and_retrieval (EmbeddingProviderConfigurationError, INTERGRAX_EMBEDDING_PROVIDER unset), reached through test_plug_03_qualification_batch.py; input: a fix or a recorded reclassification of that test (RAG owner with the PLUG-X owner). "
    "HRN-08: did NOT hold as stated in the record: the certification contradicts itself on row U (:76 and :200 against :83 and :193; note at :316); input: a PDC-X decision on row U and CE-02 under DP-38. "
    "HRN-04, HRN-05, HRN-06: CONFIRMED_SCOPED (the host_01 gates need fastmcp; the inner celery node was not run); input: one run with fastmcp and celery installed, at the joint revision."
)
HRN_ROWS = (
    ("HRN-01", "STILL BLOCKED", "ARCH-FREEZE evidence reconciliation owner", "a row-to-node map for INV-1..34"),
    ("HRN-02", "STILL BLOCKED", "ARCH-FREEZE evidence reconciliation owner", "a row-to-node map for the A-Z audit"),
    (
        "HRN-03",
        "REFUTED as a full pass",
        "RAG owner with the PLUG-X owner",
        "a fix or a recorded reclassification of the red chunker test",
    ),
    ("HRN-04", "CONFIRMED_SCOPED", "ECS-S6-01 executor", "host_01 gates run with fastmcp installed"),
    ("HRN-05", "CONFIRMED_SCOPED", "ECS-S6-01 executor", "the inner celery node run with celery installed"),
    ("HRN-06", "CONFIRMED_SCOPED", "ECS-S6-01 executor", "the inner celery node run with celery installed"),
    ("HRN-07", "STILL BLOCKED", "ARCH-FREEZE evidence reconciliation owner", "a test or a recorded non-test basis"),
    ("HRN-08", "REFUTED as stated", "PDC-X owner", "a decision on row U (pause transport) and CE-02 under DP-38"),
)
A2_043_SURFACES = (
    (
        "runtime/resilience",
        "CONFIRMED_SCOPED",
        "the records disagree on the certified SHA (W4 recertification 'READY FOR AUDIT (not CLOSED)' at e8b51e2a1 against the roadmap acceptance at f38e455cc)",
    ),
    (
        "runtime/execution",
        "CONFIRMED_SCOPED",
        "still drifting (34 commits since the baseline, 102 since f38e455cc); the EBH-2E/2G/2H gate set was not run in full",
    ),
    (
        "llm_adapters/__init__.py",
        "CONFIRMED",
        "no change after the closure at 6fa751724; the owner accepts the stage assignment",
    ),
    (
        "memory/default_memory_control_plane.py",
        "CONFIRMED_SCOPED",
        "closure at 86fafaa24; the owner accepts the stage assignment",
    ),
)
R3_BASE = "40b2357402c44f86aa6a140cf9b2ae235e82e61e"
B1_OWNER = "ECS-S5-31 (targeted replay and path-exact scoping; ECS-S5-30 classified the surfaces); the delivering item owners of the unscoped paths (AFS-W3-23-P3 for PR 1780) name the path-exact rows of their own paths"
B1_INPUT = (
    f"Counters 0 on the current or product-final revision, with no unscoped production path. Measured by R3 at {R3_BASE[:9]} (development, read-only call of historical_evidence_invalidation_violations in tests/qualification/roadmap_replay_x/_prod_delta_disposition.py, the function behind test_replay_x_prod_delta_empty_since_dup_x): 2 unscoped production paths, "
    "intergrax/applications/harness/app.py and applications/lab_application/host/main.py (both AFS-W3-23-P3, PR 1780, 3b0c8e485); scoped_prod_delta_disposition_violations returns (). "
    "Measured earlier the same day at c23930d03 the set was promotion_authority.py (AHS-XP-04, PR 1794) and the governed contractor .env.example (PR 1780): other workers scope paths while this record is written, so the set is a measurement at one revision, not a standing fact. "
    "The path of verdict 3 (intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py) is scoped by a path-exact AFS-W2-09 row (not an independent replay), so B1 is no longer 'one unscoped path' but is not zero either. The set changes with every product merge. A targeted replay at one identified revision is still missing."
)
B1_UNBLOCK = "A path-exact scoped row for each unscoped path (ordinary, by the delivering owner), then the targeted replay at one identified revision (ECS-S5-31); re-measure with the same function at that revision."
S36_RESTATED = (
    (
        "B1",
        B1_OWNER,
        B1_INPUT,
        B1_UNBLOCK,
    ),
    (
        "B2",
        "ECS-S5-31 (replay of the 962-path window 4dc76c0ea..4cc2afcb9) and ECS-S6-01 (joint revision) per class",
        "951 of 962 paths have no evidence; 11 are named in executed records only; all UNKNOWN.",
        "A classification and a replay per class on the joint revision.",
    ),
    (
        "B3",
        "ECS-S6-01 with the ARCH-FREEZE FCS owner (AFS-W4-04, AFS-W6-04)",
        "Counters 0 at FCS from an executed run (register EDER-F-0163 closure); 7b85af7ae is not FCS.",
        "An executed run at the FCS revision.",
    ),
    (
        "B4",
        "an independent verifier (a separate verifier after B1 to B3; no task named)",
        "Independent acceptance of the register closure; not given for the register row.",
        "B1 to B3 delivered, then the verification.",
    ),
    (
        "B5",
        "Operator (the roadmap is an Operator-tier path; the owner of the roadmap text is not named in any record)",
        "Roadmap text correction: the six-replay-counters statement is on line 576 of PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md at HEAD (line 574 at the ECS-S5-36 base) and carries no revision.",
        "B1 delivered; a roadmap edit by the path owner.",
    ),
    (
        "B6",
        "ECS-S5-30 or the gate owner (the gate is not changed by this record)",
        "unresolved_replay_blockers is computed over 0 register rows, so 0 is vacuous.",
        "A non-vacuous input row or a gate change by its owner.",
    ),
)


def _reblock(r, why, **kw):
    """Replace blocker fields; the first superseded value is kept once."""
    old = r["blocker"]
    r.setdefault(
        "blocker_superseded_r2",
        {**{k: old[k] for k in ("owner", "required_input", "revision", "unblock_route")}, "reason": why},
    )
    r["blocker"] = {**old, **kw}


def _a(owner, ctx):
    return f"{owner} ({ctx}, {ASSIGNED_2026_12_13})"


EAC1_MATRIX = "docs/project/maintainers/audits/ENTERPRISE_CROSS_LAYER_RESPONSIBILITY_OWNERSHIP_MATRIX_EAC1.md"
ROLE_REGISTRY = "governance/agent-control-plane/role_registry.yaml"
OWNERS_FILE = f"{CAMPAIGN}/ECS-S5-22/MODULE_OWNERS.md"
# package -> (domain, owner label, owner source). owner label None: no source names an owner.
WB08_PACKAGES = {
    "intergrax.memory": (
        "MEMORY (EAC-DOM-015)",
        "Memory domain owner",
        f"owner label: `{MATRIX}` rows EQOA-A4-029 and EQOA-A4-030 (canonical_owner `Memory domain owner`); domain: `{EAC1_MATRIX}` row EAC-DOM-015",
    ),
    "intergrax.context": (
        "CONTEXT_ENGINEERING (EAC-DOM-016)",
        "Context Engineering owner",
        f"owner label: `{MATRIX}` row EQOA-A4-031 (canonical_owner `Context Engineering owner`); domain and path: `{EAC1_MATRIX}` row EAC-DOM-016 (`intergrax/context/`)",
    ),
    "intergrax.runtime.context_lifecycle": (
        "UNIFIED_CONTEXT_LIFECYCLE (EAC-DOM-017)",
        None,
        f"the domain exists (`{EAC1_MATRIX}` row EAC-DOM-017) but no source maps this path to it and no master-matrix row names an owner for it",
    ),
    "intergrax.runtime.context": (
        "CONTEXT_ENGINEERING (EAC-DOM-016), inferred by tier, not sourced",
        None,
        f"no tracked source places `intergrax/runtime/context/`: it is absent from `{EAC1_MATRIX}`, the master matrix and `{ROLE_REGISTRY}`; `{CAMPAIGN}/ECS-S5-22/COR_DRV_CLS_RECORD.md` infers CONTEXT_ENGINEERING (EAC-DOM-016) by tier and package name and marks it 'inferred', which is not a source",
    ),
}
WB08_DECISION = (
    "Which domain owner takes the four modules that no source places: intergrax.runtime.context.citation_chain, "
    "intergrax.runtime.context.context_drift_monitor, intergrax.runtime.context.context_golden_harness and "
    "intergrax.runtime.context_lifecycle.default_ucl_reference_reader? Options: the Context Engineering owner (the name 'context'), "
    "or the owner of the UNIFIED_CONTEXT_LIFECYCLE domain, which no source names. No source recommends one."
)


WB08_STANDARD = (
    "A module takes a domain owner under one rule: it lies under a path or package that a tracked source assigns to that domain "
    "(SOURCED_PATH: the module's own file or a directory prefix named in the EAC-1 matrix, 3 modules: the two under `intergrax/context/` "
    "and `intergrax/memory/contracts/memory_reference_read.py`) or under the top-level package of the domain whose owner label the master "
    "matrix gives (DERIVED_PACKAGE: the rest of `intergrax.memory`, 17 modules, labelled `Memory domain owner` in EQOA-A4-029 and EQOA-A4-030). "
    "A package that only contains a domain word (`intergrax.runtime.context`, `intergrax.runtime.context_lifecycle`) is not placed by that rule "
    "(NOT_PLACED, 4 modules), for the same reason in both directions: the name alone is an inference. The 17 derived memory owners are the "
    "weaker basis; the owner may overrule them, and the Operator decision below covers only the 4 modules no source places."
)


def wb08_module_owner_items():
    text = read(DISPOSITION_WB08)
    line = next(x for x in text.splitlines() if x.startswith("Candidate modules:"))
    mods = re.findall(r"`(intergrax\.[A-Za-z0-9_.]+)`", line)
    need(
        len(mods) == 24 and len(set(mods)) == 24, "WB08: the disposition record must list 24 distinct candidate modules"
    )
    matrix = read(MATRIX)
    eac1 = read(EAC1_MATRIX)
    registry = read(ROLE_REGISTRY)
    need(
        '"canonical_owner": "Memory domain owner"' in matrix,
        "WB08: master matrix no longer names the Memory domain owner",
    )
    need(
        '"canonical_owner": "Context Engineering owner"' in matrix,
        "WB08: master matrix no longer names the Context Engineering owner",
    )
    for row in (
        "| EAC-DOM-015 | MEMORY |",
        "| EAC-DOM-016 | CONTEXT_ENGINEERING |",
        "| EAC-DOM-017 | UNIFIED_CONTEXT_LIFECYCLE |",
    ):
        need(row in eac1, f"WB08: {row} missing in the EAC-1 matrix")
    need(
        "intergrax/runtime/context" not in eac1,
        "WB08: the EAC-1 matrix now places intergrax/runtime/context; update WB08_PACKAGES",
    )
    need(
        "intergrax/memory" not in registry and "intergrax/context" not in registry,
        "WB08: role_registry.yaml now names module owners",
    )
    eac1_paths = set(re.findall(r"`(intergrax/[^`\s]+)`", eac1))
    out = []
    for m in mods:
        if m.startswith("intergrax.runtime.context_lifecycle."):
            pkg = "intergrax.runtime.context_lifecycle"
        elif m.startswith("intergrax.runtime.context."):
            pkg = "intergrax.runtime.context"
        elif m.startswith("intergrax.context."):
            pkg = "intergrax.context"
        else:
            need(m.startswith("intergrax.memory."), f"WB08: unexpected module {m}")
            pkg = "intergrax.memory"
        domain, owner, source = WB08_PACKAGES[pkg]
        mpath = m.replace(".", "/")
        if not owner:
            basis = "NOT_PLACED"
        elif mpath + ".py" in eac1_paths or any(p.endswith("/") and mpath.startswith(p) for p in eac1_paths):
            basis = "SOURCED_PATH"
        else:
            basis = "DERIVED_PACKAGE"
        out.append(
            {
                "module": m,
                "package": pkg,
                "domain": domain,
                "owner": owner,
                "owner_source": source,
                "basis": basis,
                "status": "OWNER_NAMED" if owner else "OWNER_DECISION_MISSING",
            }
        )
    need(
        collections.Counter(o["package"] for o in out)
        == {
            "intergrax.memory": 18,
            "intergrax.runtime.context": 3,
            "intergrax.context": 2,
            "intergrax.runtime.context_lifecycle": 1,
        },
        "WB08: package split of the 24 modules changed",
    )
    need(
        collections.Counter(o["basis"] for o in out) == {"SOURCED_PATH": 3, "DERIVED_PACKAGE": 17, "NOT_PLACED": 4},
        "WB08: the basis split of the owners changed",
    )
    return out


def render_module_owners():
    items = wb08_module_owner_items()
    named = [o for o in items if o["owner"]]
    open_ = [o for o in items if not o["owner"]]
    L = [
        "# ECS-S5-22 (WB08): owners of the 24 candidate modules",
        "",
        "Generated by `ECS-S5-27/build_campaign_b_closure.py`; `--check` rebuilds and compares. The modules are the 24 of `DISPOSITION_RECORD.md` (`Candidate modules:`).",
        "",
        "Rule: an owner is taken only from a tracked source: the master finding matrix, the EAC-1 responsibility matrix or `governance/agent-control-plane/role_registry.yaml`. The role registry names roles (orchestrator, implementer, reviewer, independent-quality-auditor), no module owner. The orchestrator routes work (`Routes the task; ... never commits`) and is the owner of none of these modules. No owner is invented.",
        "",
        f"Result: {len(named)} modules have an owner label in the master matrix; {len(open_)} have none.",
        "",
        "## One standard for the owners (R4, remark R-7)",
        "",
        WB08_STANDARD,
        "",
        "## The one missing decision",
        "",
        f"- Decision: {WB08_DECISION}",
        "- Taken by: the Operator (assigning an owner that no tracked source names is not ordinary owner work; the orchestrator does not assign it).",
        "- Until then: those four modules stay in the candidate set with no owner; the per-module judgement of the other 20 does not wait for it.",
        "",
        "## What the owner of a module decides",
        "",
        "One of: dormant-retire, dormant-keep-documented, wire-into-production, dynamic-or-test-only-by-design. Excluding a module from scope would be a requirement change (D-4, Operator). The 24 modules are a candidate set from a static import graph (`DISPOSITION_RECORD.md`), not confirmed dead code.",
        "",
        "## Owners",
        "",
        "| Module | Domain | Owner | Basis | Source |",
        "|---|---|---|---|---|",
    ]
    for o in items:
        L.append(
            f"| `{o['module']}` | {md_cell(o['domain'])} | {md_cell(o['owner'] or 'NONE (decision above)')} | {o['basis']} | {md_cell(o['owner_source'])} |"
        )
    L += [
        "",
        "The identifiers `ECS-S5-22-OWN-01..24` used by an earlier version of the closure record were never created as items in any plan or registry and are dropped.",
        "",
    ]
    return "\n".join(L)


def md_scan(directory, allowed):
    """Local-path scan over .log, .jsonl and .md; returns (hits, allowed_hits)."""
    hits, ok = [], []
    for ext in ("*.log", "*.jsonl", "*.md"):
        for p in sorted((ROOT / directory).glob(ext)):
            if LOCAL_PATH.search(p.read_text(encoding="utf-8")):
                (ok if p.name in allowed else hits).append(p.name)
    return hits, ok


def apply_r2(rows):
    matrix = {
        json.loads(x)["original_id"]: json.loads(x)["canonical_owner"] for x in read(MATRIX).splitlines() if x.strip()
    }
    by = {_key(r): r for r in rows}
    dw3 = {d["id"]: d for d in (json.loads(x) for x in read(DW3_RESULTS).splitlines() if x.strip())}
    for rid, (_k, res) in DW3_ROWS.items():
        need(
            dw3[rid]["result"] == res and dw3[rid]["revision"] == DW3_REV,
            f"DW3 result {rid} is not {res} at {DW3_REV[:9]}",
        )
    for k, (rid, res) in DW3_ROW_GROUPS.items():
        need(dw3[rid]["result"] == res and dw3[rid]["revision"] == DW3_REV, f"DW3 result {rid} is not {res}")
    need(
        dw3["A3-019-HRN-03"]["result"] == "REFUTED" and dw3["A3-019-HRN-08"]["result"] == "REFUTED",
        "DW3: HRN-03 and HRN-08 are no longer REFUTED",
    )
    need(
        all(dw3[f"A3-019-HRN-0{n}"]["result"] == "STILL BLOCKED" for n in (1, 2, 7)),
        "DW3: HRN-01, 02, 07 are no longer STILL BLOCKED",
    )
    for rid in ("A3-019-HRN-04", "A3-019-HRN-05", "A3-019-HRN-06"):
        need(dw3[rid]["result"] == "CONFIRMED_SCOPED", f"DW3: {rid} changed")
    for sha in (M1733, M1734, M1735, M1739, M1746, M1751, M1760, M1764, M1768, M1769):
        need(re.fullmatch(r"[0-9a-f]{40}", sha) is not None, "R2 merge commit is not a full sha")

    def dw3_entry(rid):
        d = dw3[rid]
        return {
            "id": rid,
            "result": d["result"],
            "revision": d["revision"],
            "evidence": d["evidence"],
            "remaining_input": d["remaining_input"],
            "unblocking_input": d["unblocking_input"],
        }

    # V2-3 and V2-7: DW3 (PR 1768) exact scope, no upgrade
    dw3_pr = {
        "pr": 1768,
        "merge_commit": M1768,
        "verification_file": DW3_VERIFICATION,
        "results_file": DW3_RESULTS,
        "revision": DW3_REV,
    }
    for rid, (key, _res) in DW3_ROWS.items():
        r = by[key]
        r["dw3_verification"] = {**dw3_pr, **dw3_entry(rid)}
        n1 = rid.startswith("N1-")
        cs = f"R2 (DW3, PR 1768, {DW3_REV[:9]}): {dw3[rid]['result']}. {dw3[rid]['evidence'].split(' | ')[0]}. Not covered: {dw3[rid]['remaining_input']}."
        if n1:
            r["negative_test_status_r2"] = (
                f"N1 (PR 1733, {M1733[:9]}) delivered the control; DW3 (PR 1768, {DW3_REV[:9]}) result {dw3[rid]['result']}. {dw3[rid]['evidence'].split(' | ')[0]}. Not covered: {dw3[rid]['remaining_input']}."
            )
            if "negative_test_evidence" in r:
                r["negative_test_evidence"] = f"{r['negative_test_evidence']} R2: {r['negative_test_status_r2']}"
            if dw3[rid]["result"] == "CONFIRMED" and r.get("negative_test_gap"):
                r["negative_test_gap_before_r2"] = r["negative_test_gap"]
                r["negative_test_gap"] = False
        else:
            r["closure_scope"] = f"{r['closure_scope']} {cs}" if r.get("closure_scope") else cs
    for key, (rid, _res) in DW3_ROW_GROUPS.items():
        parts = [d for d in dw3 if d.startswith(rid + "-")]
        by[key]["dw3_verification"] = {
            **dw3_pr,
            **dw3_entry(rid),
            "parts": [dw3_entry(p) for p in sorted(parts)],
        }

    # merged since the dossier (R2): PR, merge commit, record, verdict, effect
    def add_m(key, *entries):
        r = by[key]
        r["merged_since_dossier"] = [*(r.get("merged_since_dossier") or []), *entries]

    nochange = "No state change."

    def m1768(delivered):
        return _m(
            1768,
            M1768,
            DW3_VERIFICATION,
            delivered,
            f"{DW3_VERIFICATION} (independent-quality-auditor role, at {DW3_REV[:9]})",
            nochange,
        )

    for rid, (key, _res) in DW3_ROWS.items():
        if rid.startswith("N1-"):
            add_m(
                key,
                _m(
                    1733,
                    M1733,
                    N1_RECORD,
                    "N1: negative control or test guard for this row.",
                    f"{DW3_VERIFICATION}: {dw3[rid]['result']} (the N1 delivery had no verdict before DW3)",
                    nochange,
                ),
                m1768(f"DW3 result {dw3[rid]['result']}; not covered: {dw3[rid]['remaining_input']}."),
            )
        else:
            add_m(key, m1768(f"DW3 result {dw3[rid]['result']}; not covered: {dw3[rid]['remaining_input']}."))
    for key in DW3_ROW_GROUPS:
        add_m(
            key,
            m1768(
                f"DW3 result {dw3[DW3_ROW_GROUPS[key][0]]['result']} at {DW3_REV[:9]}; per part in dw3_verification."
            ),
        )
    add_m(
        "EQOA-A7-037",
        _m(
            1733,
            M1733,
            N1_RECORD,
            "N1 recorded that the 162 skip sites outside the register stay outside it.",
            "none: no independent verdict names this finding after N1",
            "No state change; narrows the open question (see the blocker).",
        ),
    )
    add_m(
        "EQOA-A4-015",
        _m(
            1734,
            M1734,
            N2_RECORD,
            "N2 settled rows 19, 37, 38 (propagated) and pinned rows 16, 20, 21; rows 33 and 41 were closed by #1708 and #1715; rows 8 and 46 remain.",
            f"{N2_VERDICT} (N2-V, ACCEPTED WITH FINDINGS, PR 1746)",
            "No state change: A4-015 stays an exact blocker on rows 8 and 46.",
        ),
        _m(
            1746,
            M1746,
            N2_VERDICT,
            "Independent verdict on N2 (ACCEPTED WITH FINDINGS).",
            f"{N2_VERDICT}",
            "No state change.",
        ),
    )
    prodv = f"{PRODV_VERDICT} (ACCEPTED WITH FINDINGS, PR 1735)"
    add_m(
        "CF-NEXUSLOOP-POSTURE",
        _m(
            1735, M1735, PRODV_VERDICT, "Independent verdict on #1708, #1715 and #1717 (POS-1..POS-5).", prodv, nochange
        ),
        _m(
            1751,
            M1751,
            f"{CAMPAIGN}/ECS-X-PRODV/corrections_r2/CORRECTIONS_R2.md",
            "R2: POS-2..POS-5 corrections.",
            "none: producer work, to be verified by verdict 3",
            nochange,
        ),
        _m(
            1764,
            M1764,
            f"{CAMPAIGN}/ECS-X-PRODV/corrections_r3/CORRECTIONS_R3.md",
            "R3: GraphExecutor.production_mode property, child run id decision (sharing the run id is correct, no product change), a resume test.",
            "none: producer work, to be verified by verdict 3",
            nochange,
        ),
        _m(
            1769,
            M1769,
            "tests/unit/runtime/nexus/test_p35_parallel_context_binding.py",
            "AFS-W2-08-P35: the parallel-children crash found after R3 (ValueError: Token ... different Context, model_call_attribution.py) is fixed.",
            "none: producer work (AFS-W2-08-P35)",
            nochange,
        ),
    )
    add_m(
        "CF-DSN-IN-ARGV",
        _m(1735, M1735, PRODV_VERDICT, "Independent verdict on #1709 (DSN-1..DSN-3).", prodv, nochange),
        _m(
            1739,
            M1739,
            f"{CAMPAIGN}/ECS-X-PRODV/corrections_r1/CORRECTIONS_R1.md",
            "R1: DSN-1..DSN-3 corrections.",
            f"{CAMPAIGN}/ECS-S5-27/INDEPENDENT_VERDICT_2.md (V2 re-ran R1: 106 passed)",
            nochange,
        ),
        _m(
            1760,
            M1760,
            f"{CAMPAIGN}/ECS-S5-27/INDEPENDENT_VERDICT_2.md",
            "V2: second verdict on this record (NOT ACCEPTED); says the row may close with it once V2-1 and V2-2 are done.",
            f"{CAMPAIGN}/ECS-S5-27/INDEPENDENT_VERDICT_2.md",
            nochange,
        ),
    )
    add_m(
        "ECS-S5-13",
        _m(1735, M1735, PRODV_VERDICT, "Independent verdict on b1d6fa20b (LKW-1..LKW-3).", prodv, nochange),
        _m(
            1739,
            M1739,
            f"{CAMPAIGN}/ECS-X-PRODV/corrections_r1/CORRECTIONS_R1.md",
            "R1: LKW-2 (Slack companion as an active-work source) and LKW-3 (in-flight count) corrected; LKW-1 decided without a change.",
            "none: producer work, to be verified by verdict 3",
            nochange,
        ),
    )

    # V2-1 is the DSN anchor in apply_r1. V2-2: stale rows.
    a415 = by["EQOA-A4-015"]
    a415["later_evidence_superseded_r2"] = a415["later_evidence"]
    a415["later_evidence"] = {
        "wave": "N2",
        "file": N2_RECORD,
        "verdict_file": N2_VERDICT,
        "delivered": "N2 (PR 1734) settled rows 19, 37 and 38 (propagated) and pinned rows 16, 20 and 21; rows 33 and 41 were closed by PRs 1708 and 1715. N2-V (PR 1746, ACCEPTED WITH FINDINGS) verified it. Only the Governance rows 8 and 46 remain.",
    }
    _reblock(
        a415,
        "N2 (PR 1734) and N2-V (PR 1746) settled twelve of the fourteen class-R rows; the blocker named twelve open rows.",
        owner="Governance owner (rows 8 and 46: intergrax/runtime/events/store.py:57 and intergrax/runtime/task_memory/store.py:54)",
        required_input=(
            "A decision for rows 8 and 46 between option A (keep and document as an accepted non-strict path; consequence: an ambient environment variable can redirect strict persistence) "
            "and option B (require an explicit path in the STRICT profile and refuse otherwise; consequence: every STRICT host and scenario baseline must supply paths; a requirement change). "
            "N2 recommends B, delivered as its own item with the host list. Rows 19, 37, 38 are settled; rows 16, 20, 21 are kept and pinned by tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py; the pins of rows 20 and 21 do not rest on TRACE-X, whose r5 q04, r5 q05 and r6 q02 nodes are red on development (V2-10, a re-pin item, not repaired here)."
        ),
        revision=M1746,
        unblock_route="The Governance owner decides A or B (B is a requirement change, reserved D-4; A is an accepted limitation, D-2); for B a delivered change with the host list and negative tests, for A a recorded justification; an independent check binds it.",
    )
    a415["summary_before_r2"] = a415["summary"]
    a415["summary"] = (
        "N2 (PR 1734, verified by N2-V PR 1746) settled twelve of the fourteen class-R rows; rows 8 (events/store.py:57) and 46 (task_memory/store.py:54) remain with the Governance owner (options A and B, recommendation B). The state stays EXACT_BLOCKER."
    )

    nl = by["CF-NEXUSLOOP-POSTURE"]
    nl["owning_item_status_before_r2"] = nl["owning_item_status"]
    nl["owning_item_status"] = (
        "delivered by PRs 1708, 1715 and 1717; verified by the PRODV verdict (PR 1735, ACCEPTED WITH FINDINGS); findings corrected by R2 (PR 1751) and R3 (PR 1764); the parallel-children crash found after R3 is fixed by PR 1769 (AFS-W2-08-P35); R2 and R3 and PR 1769 have no independent verification yet"
    )
    _reblock(
        nl,
        "The PRODV verdict (PR 1735) exists and R2 and R3 corrected its findings; 'none exists' was stale.",
        owner="an independent verifier designated by the orchestrator role",
        required_input=(
            "An independent verification of R3 (PR 1764) by verdict 3, naming CF-NEXUSLOOP-POSTURE: the PRODV verdict verified PRs 1708, 1715 and 1717 and returned POS-1..POS-5; R2 (PR 1751) and R3 (PR 1764) corrected them; "
            "the parallel-children crash found after R3 (ValueError: Token ... different Context, model_call_attribution.py:95) was fixed by PR 1769 (8cdddbb7a, AFS-W2-08-P35, producer work). "
            "The A4-015 rows 8 and 46 are not part of this row and stay with A4-015."
        ),
        revision=M1769,
        unblock_route="Verdict 3 runs the PRODV and R3 test files and the P35 test file at the R2 base and checks the corrected record; the A4-015 rows go to the Governance owner.",
    )
    ds = by["CF-DSN-IN-ARGV"]
    _reblock(
        ds,
        "The PRODV verdict (PR 1735) exists, R1 (PR 1739) corrected DSN-1..DSN-3 and V2 re-ran R1; 'none exists' was stale.",
        owner="an independent verifier designated by the orchestrator role",
        required_input=(
            "An independent verification by verdict 3 of the corrected record, which confirms it and closes the row or states what is missing: the PRODV verdict (PR 1735) verified PR 1709 and returned DSN-1..DSN-3; R1 (PR 1739, 204e16d62) corrected them; "
            "V2 (PR 1760) re-ran R1 (106 passed) and says the row may close with that verdict once V2-1 (the stale test-name anchor) and V2-2 are done; both are done in R2. "
            "R2 leaves the state CLOSED_WITH_RESIDUAL_BLOCKERS: only an independent verdict can close it."
        ),
        revision=M1739,
        unblock_route="Verdict 3 checks the two guard tests (test_no_worker_or_caller_passes_a_dsn_in_argv, test_worker_fails_closed_without_dsn_and_does_not_echo_values) and the record.",
    )
    w13 = by["ECS-S5-13"]
    _reblock(
        w13,
        "The PRODV verdict (PR 1735) covers b1d6fa20b and R1 (PR 1739) corrected LKW-2 and LKW-3; the designation of a verifier is done.",
        owner="Operator (decisions E4 and E5, named O-6 in the hand-over; the PostgreSQL contract test needs a qualification infrastructure grant)",
        required_input=(
            "E4 (EX-D6-01 / F-D6-02, D1-R017): a chosen durable audit backend with external anchor, or an accepted 'stated host duty' text. "
            "E5 (D6-11): the tenant-less rule is at tenant_scope.py:31-32, not at defense_plugin.py:101, so flipping allow_unscoped does not close it (V2-9); K1-C recommends deny unless declared global. "
            "The PostgreSQL A-05 contract tests (V2-5, V2-6 of ECS-S5-13/INDEPENDENT_VERDICT_2.md) were never run; they need qualification infrastructure. "
            "PR #1692 is covered by ECS-S5-13/INDEPENDENT_VERDICT_2.md (PASS WITH FINDINGS, bound to 4a143eb83); its finding V2-4 (RES-AB-5) stays open. "
            "A-07 (PR 1725, b1d6fa20b) is covered by the PRODV verdict (PR 1735, ACCEPTED WITH FINDINGS); R1 (PR 1739) corrected LKW-2 and LKW-3; LKW-1 was decided without a change (an injected runtime belongs to its owner). "
            "Residual of R1: a Slack event that arrives during the drain is dropped, and tests/host/test_slack_companion_lifecycle.py cannot run without ollama. The vendor_knowledge composition has no production caller."
        ),
        revision=M1739,
        unblock_route="The Operator records E4 and E5 (reserved); the PostgreSQL contract tests are run on qualification infrastructure granted by the Operator; verdict 3 verifies the R1 correction of LKW-2 and LKW-3.",
    )
    a737 = by["EQOA-A7-037"]
    _reblock(
        a737,
        "N1 found that the register docstring scopes the register to the nine L3 skips; the blocker did not say so.",
        owner=a737["blocker"]["owner"],
        required_input=(
            "EBH-7 skip-register owner: the owner field and the entries proposed per site in DW2_A7-037_SKIP_SITES.jsonl. "
            "Scope note: the register (tests/qualification/ebh_7/_ebh7_skip_disposition_register.py) is scoped by its own docstring to the nine pytest.skip outcomes observed in GHA L3 run 41231430749; N1 recorded that the 162 skip sites outside it stay outside. Whether those sites need rows is therefore a scope decision of the owner, not a defect of the register."
        ),
        revision=M1733,
    )

    # V2-4: owners and exact missing inputs
    a425, a442, a447 = by["EQOA-A4-025"], by["EQOA-A4-042"], by["EQOA-A4-047"]
    c25, c47 = matrix["EQOA-A4-025"], matrix["EQOA-A4-047"]
    _reblock(
        a425,
        "The row said the Operator assigns the CONFIG-X owner while its route said the orchestrator does; the orchestrator assigned the owner on 2026-12-13.",
        owner=f"{c25} (register owner per the master matrix; the CONFIG-X surface owner for module intergrax/globals, {ASSIGNED_2026_12_13})",
        required_input="The CONFIG-X surface owner decides (1) whether to extend the ambient-environment scan from intergrax/runtime to the rest of intergrax/, agents/ and applications/ (needs a classification of their reads) and (2) whether AMBIENT backend, webhook and secret selection from process env is acceptable.",
        unblock_route="The CONFIG-X surface owner decides the tiers beyond intergrax/runtime and AMBIENT selection (ordinary); accepting AMBIENT selection as a limitation would be a D-2 decision; an independent check binds the result.",
    )
    _reblock(
        a442,
        "The row said the Operator assigns a package owner for intergrax/globals; the orchestrator assigned the CONFIG-X surface owner on 2026-12-13.",
        owner=f"{matrix['EQOA-A4-042']} (register owner per the master matrix; the CONFIG-X surface owner for module intergrax/globals, {ASSIGNED_2026_12_13})",
        required_input=f"The CONFIG-X surface owner documents the residual .env.example values. DW3 (PR 1768, {DW3_REV[:9]}) confirmed the neutral defaults, the override test (red control) and the documentation rows; the .env.example values are unchanged.",
        unblock_route="The CONFIG-X surface owner documents the values (ordinary); an independent check binds it.",
    )
    _reblock(
        a447,
        "The row said the Operator names the owner of scenario contracts; the orchestrator assigned the owner on 2026-12-13.",
        owner=f"{c47} (register owner per the master matrix; the scenario contracts owner, {ASSIGNED_2026_12_13})",
        required_input="The scenario contracts owner declares ownership and lists the scenario-facing contract types (classes, not module names) it governs.",
        unblock_route="The scenario contracts owner files the declaration and the list (ordinary); an independent check binds them.",
    )
    a423 = by["EQOA-A2-023"]
    _reblock(
        a423,
        "The row said the Operator designates the reviewer; the orchestrator designated the DW3 session on 2026-12-13 and its record audit is delivered.",
        owner="ECS-S6-01 executor (orchestrator role; the run is Operator-mode or CI, core Test budget)",
        required_input=(
            "The full tests/qualification/prod_q run at the ECS-S6-01 joint revision. The reviewer is designated (the DW3 session, role independent-quality-auditor, 2026-12-13) and the closure-record audit is delivered (DW3, CONFIRMED_SCOPED at "
            f"{DW3_REV[:9]}: wording does not claim independence; corrective ddc870445 touches test-side files only, not reviewed line by line; the 'Path B' text is not locatable in the repository)."
        ),
        revision=DW3_REV,
        unblock_route="IGX_OPERATOR_HEAVY_TESTS=1 uv run pytest tests/qualification/prod_q -q > .tmp/session/ecs-s6-01/prod_q_p0.log 2>&1 at the joint revision, or a CI run of the same scope.",
    )
    wb08 = by["WB08"]
    items = wb08_module_owner_items()
    wb08["module_owner_items"] = items
    _reblock(
        wb08,
        "The row said the orchestrator assigns the owners; the orchestrator assigned one owner item per module on 2026-12-13 (listed in the row).",
        owner=f"orchestrator (role: one owner item per module, ECS-S5-22-OWN-01 to ECS-S5-22-OWN-24, {ASSIGNED_2026_12_13}; each module owner decides the fate of its module)",
        required_input=(
            "24 per-module decisions (intergrax.memory 18, intergrax.runtime.context 3, intergrax.context 2, intergrax.runtime.context_lifecycle 1; the modules are those of ECS-S5-22/DISPOSITION_RECORD.md); "
            "choices dormant-retire, dormant-keep-documented, wire-into-production, dynamic-or-test-only-by-design. Module to owner item: "
            + "; ".join(f"{o['module']} -> {o['owner'] or 'no owner named'}" for o in items)
            + "."
        ),
        unblock_route="Each module owner decides the fate of its module under its owner item (ordinary); excluding a module from scope would be D-4; an independent check binds the result.",
    )
    wb08["note"] = (
        "Area row only; WB08 has no finding in the 51. The module-to-owner-item list is in module_owner_items."
    )

    # A3-019, A2-043, A2-027, A2-031
    a319 = by["EQOA-A3-019"]
    _reblock(
        a319,
        "DW3 ran the node map and judged each HRN row; the blocker asked for a rerun that DW3 has done.",
        owner="ARCH-FREEZE evidence reconciliation owner (HRN-01, HRN-02, HRN-07); RAG owner with the PLUG-X owner (HRN-03); PDC-X owner (HRN-08); ECS-S6-01 executor (HRN-04, HRN-05, HRN-06)",
        required_input=f"Per HRN row at {DW3_REV[:9]} (DW3, PR 1768: 27 files, 2 failed, 248 passed). " + HRN_TEXT,
        revision=DW3_REV,
        unblock_route="Per row: the ARCH-FREEZE owner files the node map or the non-test basis (HRN-01, 02, 07); the RAG and PLUG-X owners fix or reclassify the chunker test (HRN-03); PDC-X decides row U and CE-02 (HRN-08); the joint-revision run with fastmcp and celery covers HRN-04..06; an independent check binds each.",
    )
    a319["hrn_rows"] = [{"row": a, "dw3_result": b, "owner": c, "input": d} for a, b, c, d in HRN_ROWS]
    a243 = by["EQOA-A2-043"]
    _reblock(
        a243,
        "DW3 ran the 36 named files and judged each surface; the blocker did not say per surface what holds.",
        owner=a243["blocker"]["owner"],
        required_input=(
            f"Per surface (DW3, PR 1768: 36 files, 411 passed at {DW3_REV[:9]}): "
            + "; ".join(f"{s}: {res}, {txt}" for s, res, txt in A2_043_SURFACES)
            + ". Single input: the HARNESS-W4 owner confirms the certified SHA and the stage assignment per surface, then a requalification at the ECS-S6-01 joint revision."
        ),
        revision=DW3_REV,
        unblock_route="The HARNESS-W4 owner confirms the SHA per surface; the ECS-S6-01 joint-revision run and an independent check bind it.",
    )
    a243["surfaces"] = [{"surface": s, "dw3_result": res, "note": txt} for s, res, txt in A2_043_SURFACES]
    a227 = by["EQOA-A2-027"]
    _reblock(
        a227,
        "The independence input (ECS-S5-34 B2) is in the repository and DW3 re-ran the SKILL-X scope; the blocker asked for both.",
        owner="ECS-S6-01 executor (orchestrator role; ECS-S5-34 B3 inventory run)",
        required_input=(
            f"ECS-S5-34 B3: the SKILL-X inventory run once at the ECS-S6-01 joint qualification revision. The independence input (B2) is already in the repository: INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md (ACCEPTED); DW3 (PR 1768) re-ran 14 files, 178 passed at {DW3_REV[:9]} (CONFIRMED_SCOPED)."
        ),
        revision=DW3_REV,
        unblock_route="The ECS-S6-01 executor runs the SKILL-X inventory at the joint revision; an independent check binds it. The state stays EXACT_BLOCKER.",
    )
    a231 = by["EQOA-A2-031"]
    _reblock(
        a231,
        "DW3 ran the allowlist test at a pinned SHA; the route asked the owner to do it.",
        owner="DUP-X owner",
        required_input=(
            f"DUP-X owner decides whether to annotate or leave the roadmap lines that still say 'FAIL retained' (lines 575, 576, 651, 710, 2240 and 2241 at {DW3_REV[:9]}). The allowlist test passes at {DW3_REV[:9]} (27 passed, DW3) and DW3 proposes an annotation."
        ),
        revision=DW3_REV,
        unblock_route="The DUP-X owner accepts or rejects the proposed annotation; an independent check binds it.",
    )

    # partly doable rows: keep only the part that is really missing
    _reblock(
        by["EQOA-A1-021"],
        "Verdict 2: the relabel is an ordinary roadmap edit (PR 1745 did the same for HARNESS-QINF-01); only the choice is missing.",
        owner=by["EQOA-A1-021"]["blocker"]["owner"],
        required_input="The ARCH-FREEZE program owner chooses: file an audit record for commit 324ad07d6, or relabel the roadmap claim at line 2020 (ENTERPRISE-FREEZE-CONTROL-01, commit 324ad07d6), whose debt-register id is EDER-F-0029. The relabel is an ordinary roadmap edit and needs no Operator act; the audit record route is real.",
    )
    _reblock(
        by["EQOA-A1-008"],
        "Verdict 2: the proposal exists (DW2); only the owner act is missing.",
        owner=by["EQOA-A1-008"]["blocker"]["owner"],
        required_input="The proposal is delivered (DW2_A1-008_MATRIX_CORRECTION.md section 2). Missing: the matrix owner applies or rejects it, maps EBH-2E, EBH-2F-R1-R1 and GOV-X1-GR10 (stages without a row) and names the 12 rows.",
    )
    _reblock(
        by["EQOA-A1-015"],
        "Verdict 2: the wording proposal exists (DW2); only the owner act and the exact-count collection are missing.",
        owner=by["EQOA-A1-015"]["blocker"]["owner"],
        required_input="The corrected wording is proposed (DW2_A1-015_COUNT_REPRODUCTION.md). Missing: the PROD-Q stage owner applies it, and an exact 438 needs a collection at 8b3db6763 (ECS-S6-01).",
    )
    _reblock(
        by["EQOA-A7-003"],
        "Verdict 2: the inventory is delivered (DW2); only the owner decision is missing.",
        owner=by["EQOA-A7-003"]["blocker"]["owner"],
        required_input="The closed-world inventory is delivered (DW2_A7-003_CLOSED_WORLD_INVENTORY.md). Missing: the ARCH-FREEZE owner adds the three ids to the reconciliation or excludes them with a reason, and decides whether DG-002 deferrals are debt.",
    )
    _reblock(
        by["EQOA-A4-045"],
        "Verdict 2: the mapping table is delivered (DW2); only the owner decision is missing.",
        owner=by["EQOA-A4-045"]["blocker"]["owner"],
        required_input="The mapping table is delivered by DW2. Missing: the PDC-X D8 artifact-reference owner decides per class whether it is mapped, kept or retired (reserved path).",
    )
    a230 = by["EQOA-A2-030"]
    _reblock(
        a230,
        "Verdict 2: part c and the targeted replay are campaign items; only parts b and d need the Operator.",
        owner=a230["blocker"]["owner"],
        required_input=(
            "Part b (Operator, reserved D-2): the original files with digests, or a recorded D-2 accepted limitation. "
            "Part c (campaign item, ECS-S5-31 and ECS-S6-01; not an Operator input): a targeted ROADMAP-REPLAY-X run with an exit code on an identified current revision. "
            "Part d (Operator-mode or CI): a run of the whole tests/qualification/ebh_7/ directory (42 files) at an identified revision. Details in the parts table."
        ),
        revision=a230["blocker"]["revision"],
    )

    # CF-S5-36-BLOCKERS: each underlying blocker restated
    s36 = by["CF-S5-36-BLOCKERS"]
    a5 = read(f"{CAMPAIGN}/ECS-S5-36/A5_007_EXACT_BLOCKERS.md")
    for b, *_ in S36_RESTATED:
        need(f"| {b} |" in a5, f"{b} not in A5_007_EXACT_BLOCKERS.md")
    s36["blockers_restated"] = [
        {"id": b, "owner": o, "input": i, "revision": "cee8531e6b5f5fafca20ce15b47c2d618cd861a4", "unblocking_input": u}
        for b, o, i, u in S36_RESTATED
    ]
    _reblock(
        s36,
        "The row asked for briefs that are not in git; R2 restates input, owner, revision and unblocking input of each of B1 to B6 and points to the parts of A2-030 in its own row.",
        owner="ECS-S6-01 executor (orchestrator role); ECS-S5-31 (B1, B2); ARCH-FREEZE FCS owner (B3); an independent verifier (B4); Operator (B5, roadmap text, Operator-tier path); ECS-S5-30 or the gate owner (B6)",
        required_input="Per blocker (the row's blockers_restated list, revision cee8531e6, source A5_007_EXACT_BLOCKERS.md and ECS-S5-31/REQUALIFICATION_BINDINGS.md): "
        + " ".join(f"{b}: owner {o}; input: {i}; unblocking input: {u}" for b, o, i, u in S36_RESTATED)
        + " The A2-030 parts are in EQOA-A2-030.",
        revision="cee8531e6b5f5fafca20ce15b47c2d618cd861a4",
        unblock_route="Each blocker is delivered by its own owner as listed; B4 follows B1 to B3; an independent check binds the result.",
    )

    # V2-8: the scan covers .md; A2-024 revision binding
    hits, ok = md_scan(DOABLE, MD_SCAN_ALLOWED)
    need(not hits, f"local path left in {hits}")
    need("DW1_INDEPENDENT_VERDICT.md" in ok, "the DW1 verdict no longer quotes a local path; drop the exception")
    lp = by["CF-DW1-LOG-PATHS"]
    lp["md_scan"] = {
        "directory": DOABLE,
        "extensions": [".log", ".jsonl", ".md"],
        "allowed_exceptions": {k: v for k, v in MD_SCAN_ALLOWED.items() if k in ok},
        "result": "one .md file quotes a local drive path and the local user home: DW1_INDEPENDENT_VERDICT.md; it is a verdict file, is not edited by this record, and quotes the paths it found in the unsanitised logs",
    }
    lp["closure_basis"] = (
        "deterministic builder check over .log, .jsonl and .md (no independent verdict; evidence hygiene only); the one .md hit is the DW1 verdict file, listed as an exception in md_scan"
    )
    by["EQOA-A2-024"]["closure_scope"] = (
        "Closed at ce8b857c1bcb4c6f4ed43af91a2ef53eb8cfd97d only (refuted at that revision and re-confirmed at the DRV head: 2 platform skips); not re-run at HEAD or at any later revision."
    )
    # N-D3-1 note of A5-002 no longer says who assigns
    r502 = by["EQOA-A5-002"]
    r502["residual_note"] = (
        "N-D3-1 (the LLM adapters owner is not named in any record) is a separate claim, not part of this finding."
    )

    # area rows: recompute the aggregate of finding blockers
    for r in rows:
        if r["kind"] != "work_area" or r["work_area"] == "WB08" or not r.get("blocker"):
            continue
        blocked = [
            x for x in rows if x["kind"] == "finding" and x["work_area"] == r["work_area"] and x["state"] != "CLOSED"
        ]
        r["blocker"] = {
            **r["blocker"],
            "owner": "; ".join(sorted({x["blocker"]["owner"] for x in blocked})),
            "consuming_item": ", ".join(sorted({x["blocker"]["consuming_item"] for x in blocked})),
        }
    resolve_all(rows, matrix)
    need(
        sum(1 for r in rows if r["kind"] == "finding" and r["state"] == "EXACT_BLOCKER") == 32,
        "R2 changed the number of exact blockers; a state change needs an independent verdict",
    )
    return rows


def render_r2(rows):
    by = {_key(r): r for r in rows}
    L = [
        "",
        "### 4.7 R2: record refreshed against INDEPENDENT_VERDICT_2.md (base `" + R2_BASE[:9] + "`)",
        "",
        "No state changed in R2. Counts before and after: 15 CLOSED, 4 CLOSED_WITH_RESIDUAL_BLOCKERS, 32 EXACT_BLOCKER of 51 findings; 13 W2 items; 12 work areas. The rows whose text changed are listed below; the earlier value is kept in `blocker_superseded_r2` of the JSONL row. R2 ran no product test; every run quoted is the run of the cited verdict file.",
        "",
        "| Row | Earlier value (owner; input) | Reason |",
        "|---|---|---|",
    ]
    for r in rows:
        e = r.get("blocker_superseded_r2")
        if e:
            L.append(f"| {_key(r)} | {md_cell(e['owner'])}; {md_cell(e['required_input'])} | {md_cell(e['reason'])} |")
    L += [
        "",
        "DW3 (PR 1768, revision `"
        + DW3_REV[:9]
        + "`) is cited with its exact result per row. CONFIRMED only for A4-042 and A2-049 (and the N1 controls of A3-011, ECS-S5-04, 08, 12); everything else is CONFIRMED_SCOPED or worse. No result is upgraded.",
        "",
        "| Row | DW3 result | Not covered | Unblocking input |",
        "|---|---|---|---|",
    ]
    for r in rows:
        d = r.get("dw3_verification")
        if d:
            L.append(
                f"| {_key(r)} | {d['result']} | {md_cell(d['remaining_input'])} | {md_cell(d['unblocking_input'])} |"
            )
    a319 = by["EQOA-A3-019"]
    L += ["", "A3-019 per HRN row (DW3):", "", "| HRN row | DW3 result | Owner | Input |", "|---|---|---|---|"]
    L += [
        f"| {h['row']} | {h['dw3_result']} | {md_cell(h['owner'])} | {md_cell(h['input'])} |" for h in a319["hrn_rows"]
    ]
    L += ["", "A2-043 per surface (DW3):", "", "| Surface | DW3 result | Note |", "|---|---|---|"]
    L += [f"| {s['surface']} | {s['dw3_result']} | {md_cell(s['note'])} |" for s in by["EQOA-A2-043"]["surfaces"]]
    L += [
        "",
        "CF-S5-36-BLOCKERS, each underlying blocker (revision `cee8531e6`):",
        "",
        "| Blocker | Owner | Input | Unblocking input |",
        "|---|---|---|---|",
    ]
    L += [
        f"| {b['id']} | {md_cell(b['owner'])} | {md_cell(b['input'])} | {md_cell(b['unblocking_input'])} |"
        for b in by["CF-S5-36-BLOCKERS"]["blockers_restated"]
    ]
    lp = by["CF-DW1-LOG-PATHS"]["md_scan"]
    L += [
        "",
        f"CF-DW1-LOG-PATHS (V2-8): the scan covers {', '.join(lp['extensions'])}. Result: {lp['result']}. Exceptions are named in the builder (`MD_SCAN_ALLOWED`) and a new hit fails the build.",
        "A2-024 is closed at `ce8b857c1` only and was not re-run later (closure scope in section 4.4).",
        "",
    ]
    return L


VERDICT_3 = f"{CAMPAIGN}/ECS-S5-27/INDEPENDENT_VERDICT_3.md"
M1766 = "d977435723d787569f4cf8fb4230946a907b0a7f"
M1780 = "3b0c8e485c3ac45c9a769dd50909c6279a59773d"
M1781 = "09cba1adbc75487e949cc7409d77c2c6abc8137b"
M1784 = "de906417234de42633ea12685258497e0b43f5b4"
STALE_VERDICT_3 = "none: producer work, to be verified by verdict 3"
ORCHESTRATOR_OWNER_FIX = (
    "(orchestrator role",
    "(item executor in an implementer or tester role, routed by the orchestrator role",
)
V4 = "an independent verifier (verdict 4, independent-quality-auditor role)"


def orchestrator_owned_blockers(rows):
    """Blockers whose owner is the orchestrator itself or an item executor labelled as the orchestrator role."""
    bad = []
    for r in rows:
        b = r.get("blocker")
        if not b:
            continue
        own = b["owner"]
        if (
            re.match(r"orchestrator\b", own)
            or "(orchestrator role" in own
            or "designated by the orchestrator" in own
            or re.search(r"(^|; )the orchestrator\b(?! role (routes|assigns|designates))", own)
        ):
            bad.append(f"{_key(r)}: {own}")
    return bad


def apply_r3(rows):
    matrix = {
        json.loads(x)["original_id"]: json.loads(x)["canonical_owner"] for x in read(MATRIX).splitlines() if x.strip()
    }
    by = {_key(r): r for r in rows}
    need((HERE / "INDEPENDENT_VERDICT_3.md").exists(), "INDEPENDENT_VERDICT_3.md is missing")
    v3 = read(VERDICT_3)
    for token in ("V3-1", "V3-2", "V3-3", "V3-4", "V3-5", "V3-6", "V3-7", "NOT ACCEPTED"):
        need(token in v3, f"verdict 3 no longer contains {token}")
    env = read(".env.example")
    need("Polish EXAMPLE" in env and "INTERGRAX_DEFAULT_LANGUAGE=pl" in env, ".env.example comments or values changed")

    def add_m(key, *entries):
        r = by[key]
        r["merged_since_dossier"] = [*(r.get("merged_since_dossier") or []), *entries]

    # V3-5: stale strings
    a311 = by["EQOA-A3-011"]
    a311["summary_before_r3"] = a311["summary"]
    a311["summary"] = (
        "Corrected and verified. The proof is a real-tree AST gate plus a seeded negative control: N1 (PR 1733) delivered the control and DW3 (PR 1768, 95d52d254) confirmed it (9 files exit 0, 126 passed, 13 skipped; the red control exit 1, 1 failed, 7 passed)."
    )
    a311["residual_note_before_r3"] = a311["residual_note"]
    a311["residual_note"] = (
        "None for the seeded negative: it exists and was run red by DW3. The 13 skipped cells of that DW3 run are extras-dependent and are not attributed to this row."
    )
    a502 = by["EQOA-A5-002"]
    a502["summary_before_r3"] = a502["summary"]
    a502["summary"] = (
        "P3b ran 38 passed, 0 skipped with the extras installed (its own run). DW3 (PR 1768, 95d52d254) ran 25 passed, 13 skipped (google.genai absent 7, langchain_core absent 6) and returned CONFIRMED_SCOPED: the 13 stream-guard cells did not run there. The separate residual N-D3-1 is not a defect of A5-002."
    )
    a420 = by["EQOA-A4-020"]
    a420["summary_before_r3"] = a420["summary"]
    a420["summary"] = (
        "The closed list is an owner ratification. The seeded negative control was delivered and verified in DW1; what is open is the owner decision that the ratified list is acceptable."
    )
    need(
        "debt-register id is EDER-F-0029" in by["EQOA-A1-021"]["blocker"]["required_input"],
        "A1-021 wording not updated",
    )

    # V3-3: A4-042
    a442 = by["EQOA-A4-042"]
    _reblock(
        a442,
        "V3-3: documenting the residual .env.example values is ordinary work; R3 did it. The row cannot be closed by the record that wrote it.",
        owner=f"{V4}; CONFIG-X owner (register owner per the master matrix) only if verdict 4 finds the comments wrong",
        required_input=(
            "R3 (ECS-S5-27-R3) annotated the four Polish example values of .env.example (INTERGRAX_DEFAULT_LANGUAGE=pl, _LOCALE=pl-PL, _REGION=pl-PL, _TIMEZONE=Europe/Warsaw) with a comment block: what they are (example values, not defaults), who reads them (GlobalSettings, intergrax/globals/settings.py lines 35-41, consumed as GLOBAL_SETTINGS.default_* fallbacks) and the default when unset (en, en-US, en-US, UTC). The values are unchanged. "
            "Verdict 4 reads .env.example and intergrax/globals/settings.py and confirms the comment is true; only then the residual closes. tests/unit/docs/test_root_env_example.py reads the file."
        ),
        revision=R3_BASE,
        unblock_route="Verdict 4 reads the comment block against settings.py and the consumers; a wrong comment goes back to the CONFIG-X owner (ordinary).",
    )
    a442["closure_scope_before_r3"] = a442["closure_scope"]
    a442["closure_scope"] = a442["closure_scope"].replace(
        "Not covered: residual .env.example values (owner decision) unchanged.",
        "Not covered by any verdict: the .env.example comment block added by R3 (the values are unchanged).",
    )
    need("added by R3" in a442["closure_scope"], "A4-042 closure scope was not updated")

    # V3-6: ECS-S5-13
    w13 = by["ECS-S5-13"]
    for m in w13["merged_since_dossier"]:
        if m["pr"] == 1739 and m["independent_verdict"] == STALE_VERDICT_3:
            m["independent_verdict"] = (
                f"{VERDICT_3}: verdict 3 ran tests/unit/queueing/test_document_store_worker_in_flight_count.py (pass) but did not read the LKW-2 and LKW-3 diffs of PR 1739; it did not find test_slack_companion_active_work.py and test_injected_sync_runtime_ownership.py by name. "
                "Both files exist in the tree under applications/local_workspace_application/tests/hosting/ (added by PR 1739); verdict 3 did not run them. Verdict 4 reads the diffs and runs them"
            )
    need(
        not any(m["independent_verdict"] == STALE_VERDICT_3 for m in w13["merged_since_dossier"]),
        "ECS-S5-13 still has the stale verdict string",
    )
    nb = w13["blocker"]
    _reblock(
        w13,
        "V3-6: verdict 3 ran one test file of R1 and did not read the LKW diffs; the route said verdict 3 verifies them.",
        unblock_route=nb["unblock_route"].replace(
            "verdict 3 verifies the R1 correction of LKW-2 and LKW-3.",
            "verdict 3 ran test_document_store_worker_in_flight_count.py (pass) but read no LKW diff of PR 1739; verdict 4 reads the LKW-2 and LKW-3 diffs of PR 1739 and runs test_slack_companion_active_work.py and test_injected_sync_runtime_ownership.py (applications/local_workspace_application/tests/hosting/).",
        ),
    )
    need("verdict 4 reads the LKW-2" in w13["blocker"]["unblock_route"], "ECS-S5-13 route was not updated")

    # CF-NEXUSLOOP-POSTURE (V3-1, V3-7)
    nl = by["CF-NEXUSLOOP-POSTURE"]
    for m in nl["merged_since_dossier"]:
        if m["pr"] in (1751, 1764) and m["independent_verdict"] == STALE_VERDICT_3:
            m["independent_verdict"] = (
                f"{VERDICT_3} (verdict 3 ran the R2 tests: 21 + 4 passed, no revert control; the R3 tests with a revert control: 2 failed, 7 passed; V3-1: the engine, the UAEP executor and the context manager are not covered)"
            )
    need(
        not any(m["independent_verdict"] == STALE_VERDICT_3 for m in nl["merged_since_dossier"]),
        "NEXUSLOOP still has the stale verdict string",
    )
    add_m(
        "CF-NEXUSLOOP-POSTURE",
        _m(
            1766,
            M1766,
            f"{CAMPAIGN}/ECS-X-PRODV/corrections_r4/CORRECTIONS_R4.md",
            "R4: a delegated child never sees another execution's pending context-assembly id (peek_pending_context_assembly_event_id).",
            f"{VERDICT_3} (read in full; revert control exit 1, 3 failed, 11 passed)",
            "No state change. V3-7 (INFO): a helper started with loop.run_in_executor or threading.Thread has no Context copy, sees an empty stack and loses the id; not introduced by 1766, untested.",
        ),
        _m(
            1781,
            M1781,
            "tests/unit/agents/test_uaep_executor_context_assembly_posture.py",
            "AFS-W3-23-P2 (OD-031): UAEPExecutor(production_mode=True) raises UAEPBlockedError without a context engine or LLM adapter. The same PR changed posture_contract.py (PostureDeclaring protocol, declared_production_mode used by require_production_collaborator and effective_posture), agent_engine.py and graph_executor.py (set_retry_policy).",
            "none: producer work after verdict 3; verdict 3 did not read it",
            "No state change. It checks the UAEP executor's own flag only: a lab UAEP executor inside a production loop still skips (V3-1 is not closed by it). Verdict 4 reads it.",
        ),
    )
    nl["owning_item_status_before_r3"] = nl["owning_item_status"]
    nl["owning_item_status"] = (
        "delivered by PRs 1708, 1715 and 1717; verified by the PRODV verdict (PR 1735); corrected by R2 (PR 1751), R3 (PR 1764), R4 (PR 1766) and PR 1769; R3, R4 and PR 1769 were read or run by verdict 3 (PR 1784, NOT ACCEPTED), which found V3-1 (an explicit executor with a lab engine, lab UAEP executor and default context manager passes the production posture check). "
        "The correction of V3-1 is item ECS-X-PRODV-R5; it is not delivered and no R5 record exists in the repository"
    )
    _reblock(
        nl,
        "Verdict 3 (PR 1784) exists and found V3-1; 'designated by the orchestrator role' named no owner.",
        owner=f"{V4}; Execution Engine owner (NexusLoop posture correction, item ECS-X-PRODV-R5)",
        required_input=(
            "V3-1 (verdict 3, MEDIUM): an explicit GraphExecutor with a lab AgentEngine, a lab UAEP executor and a default ContextManager is accepted by a production NexusLoop and reports production_mode=True. Correction, item ECS-X-PRODV-R5 (not delivered, no record exists): pass the engine into effective_posture(router, retry_engine, handoff, engine), require a context manager with engine and adapter, add a seeded negative in tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py; or the Operator records an accepted limitation (D-2). "
            f"Verdict 4 then verifies R5. PR 1781 ({M1781[:9]}) changed posture_contract.py after verdict 3 and fixes the UAEP executor's own flag only; verdict 4 reads it. The row stays CLOSED_WITH_RESIDUAL_BLOCKERS. The A4-015 rows 8 and 46 are not part of this row."
        ),
        revision=M1781,
        unblock_route="The Execution Engine owner delivers R5 (ordinary) or the Operator records the accepted limitation (D-2); verdict 4 reads R5, PR 1781 and PR 1766 and runs the posture tests with a revert control.",
    )

    # CF-DSN-IN-ARGV: closed by verdict 3, with its scope
    ds = by["CF-DSN-IN-ARGV"]
    ds["state_before_r3"] = ds["state"]
    ds["blocker_before_r3"] = ds["blocker"]
    ds["state"] = "CLOSED"
    ds["blocker"] = None
    ds["residual_note"] = (
        "Scope of the guard: tests/qualification/dist_scale_x/*.py only. A worker or caller outside that directory is not scanned. PR 1781 (09cba1adb) later changed one line of the guard test (getattr(elt, 'lineno', node.lineno) to elt.lineno); R3 did not re-run it, so verdict 4 confirms the unchanged behaviour."
    )
    ds["closure_basis"] = (
        f"{VERDICT_3} (PR 1784, de9064172): 'may be closed by this verdict'. 28 tests of test_dist_scale_x_worker_dsn_not_in_argv.py pass (including test_no_worker_or_caller_passes_a_dsn_in_argv and test_worker_fails_closed_without_dsn_and_does_not_echo_values; 12 seeded argv forms flagged, 3 clean forms accepted); seeded control zz_seed_dsn.py: exit 1, 1 failed, 27 passed."
    )
    ds["closure_scope"] = (
        "Closed at the revision of verdict 3 (a8b89f4d4) for the DSN-in-argv guard of tests/qualification/dist_scale_x/*.py; the guard does not scan other directories."
    )
    add_m(
        "CF-DSN-IN-ARGV",
        _m(
            1784,
            M1784,
            VERDICT_3,
            "Verdict 3 (NOT ACCEPTED as a whole) says this row may be closed; the row is closed here with the scope above.",
            f"{VERDICT_3}",
            "State CLOSED_WITH_RESIDUAL_BLOCKERS to CLOSED.",
        ),
        _m(
            1781,
            M1781,
            "tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py",
            "One line of the guard test changed by AFS-W3-23-P2.",
            "none: producer work after verdict 3",
            "No state change; verdict 4 confirms unchanged behaviour.",
        ),
    )

    # A4-031 (OD-031) and A4-040 (D-3): delivered, not verified
    a431 = by["EQOA-A4-031"]
    _reblock(
        a431,
        "PR 1781 delivered the correction and AF-PKG2-D01 records the decision; neither is independently verified.",
        owner=f"{V4}; Operator (confirms the transcription of AF-PKG2-D01, reserved D-4, only if verdict 4 finds it insufficient)",
        required_input=(
            f"Verdict 4 reads the diff of PR 1781 ({M1781[:9]}): UAEPExecutor with production_mode=True raises UAEPBlockedError when the context engine or the LLM adapter is missing (uaep_executor.py, after the runtime context build), and runs tests/unit/agents/test_uaep_executor_context_assembly_posture.py (3 strict negatives, 1 laboratory control) with a red control. "
            "AF-PKG2-D01 (ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md, merged by PR 1778 c23930d03) records option (a) as a transcription relayed by the orchestrator, not Operator-written."
        ),
        revision=M1781,
        unblock_route="Verdict 4 verifies PR 1781; the row stays an exact blocker until then (a delivered correction is not a verified one).",
    )
    a431["summary"] = (
        "P2A line 373 had a conditional skip with no fail-closed branch (gap class G-DEC). PR 1781 (09cba1adb) delivered the fail-closed branch for production_mode=True; it is not independently verified."
    )
    a440 = by["EQOA-A4-040"]
    _reblock(
        a440,
        "PR 1780 delivered the classification and the strict-serving refusal and AF-PKG2-D02 records the decision; neither is independently verified.",
        owner=f"{V4}; Operator (confirms the transcription of AF-PKG2-D02, reserved, only if verdict 4 finds it insufficient)",
        required_input=(
            f"Verdict 4 reads the diff of PR 1780 ({M1780[:9]}) and runs tests/unit/architecture/test_afs_w3_23_serving_classification.py with a red control: eight direct uvicorn.run sites classified (none strict-capable), refuse_strict_development_serving in intergrax/applications/_shared/development_serving_guard.py, strict profile refused at the lab host import and in the harness serve, the governed contractor queue worker defaulting to false. "
            "AF-PKG2-D02 (merged by PR 1778) records option (b) as a transcription relayed by the orchestrator, not Operator-written. The classification document claims acceptance of D-02 and D-03; the register row is the tracked record."
        ),
        revision=M1780,
        unblock_route="Verdict 4 verifies PR 1780; the row stays an exact blocker until then.",
    )
    a440["summary"] = (
        "Governed by DP-19 (APPLICATION_HOSTING.md:585) plus the G-01 ceiling gate. PR 1780 (3b0c8e485) delivered the eight-site classification, the strict-serving refusal and a count gate (AFS-W3-23-P3); it is not independently verified. It does not gate S5 or S6."
    )
    add_m(
        "EQOA-A4-031",
        _m(
            1781,
            M1781,
            "tests/unit/agents/test_uaep_executor_context_assembly_posture.py",
            "AFS-W3-23-P2: fail closed on the unset UAEP context assembly in strict posture (OD-031).",
            "none: producer work after verdict 3",
            "No state change: delivered, not verified.",
        ),
    )
    add_m(
        "EQOA-A4-040",
        _m(
            1780,
            M1780,
            "docs/project/maintainers/qualification/AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md",
            "AFS-W3-23-P3: classify the eight direct serving sites, refuse strict development serving, pin retention scope.",
            "none: producer work after verdict 3",
            "No state change: delivered, not verified.",
        ),
    )

    # V3-4: WB08
    wb08 = by["WB08"]
    items = wb08_module_owner_items()
    wb08["module_owner_items"] = items
    unowned = [o["module"] for o in items if not o["owner"]]
    need(len(unowned) == 4, "WB08: the number of modules without an owner changed")
    _reblock(
        wb08,
        "V3-4: the owner was the orchestrator and the 24 owner items existed only in the dossier. Owners are now taken from tracked sources, per module, in ECS-S5-22/MODULE_OWNERS.md.",
        owner="Memory domain owner (18 modules); Context Engineering owner (2 modules); Operator (4 modules with no named owner)",
        required_input=(
            f"24 per-module decisions; the owner of each module and the source of that owner are in {OWNERS_FILE} (generated by this builder): Memory domain owner 18 (master matrix EQOA-A4-029, EQOA-A4-030; EAC-DOM-015), Context Engineering owner 2 (master matrix EQOA-A4-031; EAC-DOM-016). "
            "The single missing decision: which owner takes intergrax.runtime.context.citation_chain, context_drift_monitor, context_golden_harness and intergrax.runtime.context_lifecycle.default_ucl_reference_reader; no tracked source places them (the Operator names the owner). "
            "Choices per module: dormant-retire, dormant-keep-documented, wire-into-production, dynamic-or-test-only-by-design. The ids ECS-S5-22-OWN-01..24 are dropped; they were never created."
        ),
        revision=wb08["blocker"]["revision"],
        unblock_route="The Operator names the owner of the four modules; each owner then decides the fate of its modules (ordinary); excluding a module from scope would be D-4; an independent check binds the result.",
    )
    wb08["note"] = f"Area row only; WB08 has no finding in the 51. Owners per module: {OWNERS_FILE}."

    # V3-2: B1
    s36 = by["CF-S5-36-BLOCKERS"]
    for b in s36["blockers_restated"]:
        if b["id"] == "B1":
            b["revision"] = R3_BASE

    # orchestrator is never the owner of another owner's work
    for r in rows:
        b = r.get("blocker")
        if b and ORCHESTRATOR_OWNER_FIX[0] in b["owner"]:
            b["owner"] = b["owner"].replace(*ORCHESTRATOR_OWNER_FIX)
    # area rows: recompute the aggregate of finding blockers
    for r in rows:
        if r["kind"] != "work_area" or r["work_area"] == "WB08" or not r.get("blocker"):
            continue
        blocked = [
            x for x in rows if x["kind"] == "finding" and x["work_area"] == r["work_area"] and x["state"] != "CLOSED"
        ]
        r["blocker"] = {
            **r["blocker"],
            "owner": "; ".join(sorted({x["blocker"]["owner"] for x in blocked})),
            "consuming_item": ", ".join(sorted({x["blocker"]["consuming_item"] for x in blocked})),
        }
    s36["blocker"]["owner"] = s36["blocker"]["owner"].replace(*ORCHESTRATOR_OWNER_FIX)
    need(not orchestrator_owned_blockers(rows), f"orchestrator-owned blockers: {orchestrator_owned_blockers(rows)}")
    resolve_all(rows, matrix)
    c = collections.Counter(r["state"] for r in rows if r["kind"] == "finding")
    need(
        (c["CLOSED"], c["CLOSED_WITH_RESIDUAL_BLOCKERS"], c["EXACT_BLOCKER"]) == (15, 4, 32),
        "R3 changed a finding state; a state change needs an independent verdict",
    )
    return rows


V3_TABLE = (
    (
        "V3-1",
        "MEDIUM",
        "CF-NEXUSLOOP-POSTURE",
        "Not fixed here (product work, item ECS-X-PRODV-R5, not delivered). The residual names the correction, the owner and verdict 4; PR 1781 is listed as changed after verdict 3. The row stays CLOSED_WITH_RESIDUAL_BLOCKERS.",
    ),
    (
        "V3-2",
        "MEDIUM",
        "CF-S5-36-BLOCKERS B1",
        "Measured at the R3 base with the existing function: 2 unscoped paths (harness/app.py, lab_application/host/main.py, both PR 1780), not the SQLite path, which is scoped. B1 restated with the revision, the paths and the missing input; it stays a blocker.",
    ),
    (
        "V3-3",
        "MEDIUM",
        "EQOA-A4-042",
        ".env.example annotated (values unchanged). The row stays CLOSED_WITH_RESIDUAL_BLOCKERS: verdict 4 confirms the comment.",
    ),
    (
        "V3-4",
        "MEDIUM",
        "WB08 (ECS-S5-22)",
        "Owners derived per module from tracked sources into ECS-S5-22/MODULE_OWNERS.md: 20 modules have an owner, 4 need one Operator decision. Invented ids dropped; no orchestrator-owned blocker remains (guarded by a test).",
    ),
    (
        "V3-5",
        "LOW",
        "A3-011, A5-002 (A4-020, A1-021)",
        "Strings regenerated from DW3 and later evidence; A4-020 summary and the A1-021 wording (register id EDER-F-0029, roadmap claim line 2020) corrected.",
    ),
    (
        "V3-6",
        "LOW",
        "ECS-S5-13",
        "Route says verdict 3 ran one test file and read no LKW diff; verdict 4 reads them. The two Slack test files exist under applications/local_workspace_application/tests/hosting/ (verdict 3 searched by name and did not find them).",
    ),
    (
        "V3-7",
        "INFO",
        "CF-NEXUSLOOP-POSTURE",
        "Stated: a helper started with run_in_executor or threading.Thread has no Context copy and loses the pending id; pre-existing, untested.",
    ),
)


def render_r3(rows):
    by = {_key(r): r for r in rows}
    ds = by["CF-DSN-IN-ARGV"]
    L = [
        "",
        "### 4.8 Settlement of verdict 3 (R3)",
        "",
        f"Verdict 3 is `{VERDICT_3}` (PR 1784, `{M1784[:9]}`, NOT ACCEPTED). R3 ran on development at `{R3_BASE[:9]}`. This record writes no verdict and promotes no state except what verdict 3 allows (CF-DSN-IN-ARGV). The text of this section is the R3 text, kept as history: its statements that R5 is not delivered, that verdict 4 is still to read or confirm something, or that A4-031, A4-040 and A4-042 wait for it are superseded by section 4.9.",
        "",
        "| Finding | Severity | Row | What R3 did |",
        "|---|---|---|---|",
    ]
    for f, sev, row, what in V3_TABLE:
        L.append(f"| {f} | {sev} | {md_cell(row)} | {md_cell(what)} |")
    L += [
        "",
        f"- CF-DSN-IN-ARGV is {ds['state']}: {ds['closure_scope']} {ds['residual_note']}",
        "- A4-031 (OD-031) and A4-040 (D-3): PRs 1781 and 1780 delivered the corrections and PR 1778 recorded AF-PKG2-D01 and AF-PKG2-D02 (transcriptions, not Operator-written); at R3 both rows stayed exact blockers until verdict 4 verified the PRs. Verdict 4 did; section 4.9 holds their present state.",
        f"- WB08 owners: `{OWNERS_FILE}`.",
        "- Rule guarded by a test: no blocker is owned by the orchestrator, and no executor is labelled as the orchestrator role; the role only routes (role_registry.yaml).",
    ]
    return L


# ======================================================================================
# ECS-S5-27-R4: answers INDEPENDENT_VERDICT_4.md (V4-1..V4-5, R-1..R-8) and the point-7 check.
# Verdict 4 is PR 1816 (head 0d5ac756e). Its file is not on development when R4 is written; it is
# cited as text and never read by the builder. Every other claim is checked against a committed file.
# ======================================================================================
R4_BASE = "beb52a902a8dec69775102a8abfc4d94420d682d"
VERDICT_4 = f"{CAMPAIGN}/ECS-S5-27/INDEPENDENT_VERDICT_4.md"
V4_HEAD = "0d5ac756e2813a7ee929fb67285be4a76f4dece5"
V4_REV = "65338a36bdff5943dd4535dfab10ea2a8efa6eb0"
M1811 = V4_REV
M1800 = "a75edf37c873276a326fa730185ce705ce18fb4a"
M1809 = "74d5e8e7c0bce3aaff5c2d3eacdb81af27535e9d"
R5_RECORD = f"{CAMPAIGN}/ECS-X-PRODV/corrections_r5/RECORD.md"
VERDICT_4_CITE = f"{VERDICT_4} (PR 1816, head {V4_HEAD[:9]}, NOT ACCEPTED as a whole; bound to {V4_REV[:9]}; read from the PR head, the file is merged separately)"
D01 = "AF-PKG2-D01"
TRANSCRIPTION = "a transcription relayed by an orchestrator, not Operator-written (ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md, rows AF-PKG2-D01 to AF-PKG2-D07)"

# V4-1: the real unscoped production paths at R4_BASE, by the PR that delivered them. Measured by R4 with
# historical_evidence_invalidation_violations (which keeps one path per tier root) and the same module's
# _prod_diff_paths minus REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS; a measurement at one revision, not a standing fact.
B1_COUNTS = {"intergrax": 30, "agents": 0, "applications": 2}
B1_DIFF_PATHS = {"intergrax": 121, "agents": 0, "applications": 20}
B1_PATHS = (
    (
        "PR 1780 (AFS-W3-23-P3, 3b0c8e485)",
        (
            "intergrax/applications/_shared/development_serving_guard.py",
            "intergrax/applications/_shared/unwired_queue_worker_refusal.py",
            "intergrax/applications/harness/app.py",
            "applications/governed_contractor_application/.env.example",
            "applications/lab_application/host/main.py",
        ),
    ),
    (
        "PR 1788 (AFS-W3-23-P4, 9fbd1768d)",
        (
            "intergrax/applications/_shared/business_agent_deploy_wiring.py",
            "intergrax/applications/_shared/unconsumed_profile_value_admission.py",
            "intergrax/applications/contracts/business_agent_deployment.py",
        ),
    ),
    (
        "PR 1812 (AFS-W2-08-P42, beb52a902)",
        ("intergrax/applications/_shared/profile_resolution/execution_admission.py",),
    ),
    (
        "PR 1793 (AHS-XP-03, 40b235740)",
        (
            "intergrax/memory/contracts/trusted_experience.py",
            "intergrax/memory/stores/sqlite_trusted_experience_store.py",
            "intergrax/memory/trusted_experience_service.py",
            "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
            "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
            "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        ),
    ),
    (
        "PR 1794 (AHS-XP-04, d919674b2)",
        (
            "intergrax/runtime/adaptive/adaptation_executor.py",
            "intergrax/runtime/adaptive/promotion_authority.py",
        ),
    ),
    (
        "PR 1792 (AHS-XP-01, 78197ad3d)",
        (
            "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
            "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
            "intergrax/runtime/execution/child.py",
            "intergrax/runtime/execution/deadline_authority/projection.py",
            "intergrax/runtime/task/root_execution_port.py",
        ),
    ),
    (
        "PR 1792 and PR 1789 (AHS-XP-01, AHS-XP-02)",
        ("intergrax/runtime/adaptive/agent_design_search/search_controller.py",),
    ),
    (
        "PR 1789 (AHS-XP-02, b2d31edc1)",
        (
            "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
            "intergrax/runtime/execution/budget/aggregate_accounting.py",
        ),
    ),
    (
        "PR 1790 (AHS-XP-05, 12cadfc31)",
        (
            "intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py",
            "intergrax/runtime/adaptive/profile_promotion.py",
        ),
    ),
    (
        "PR 1808 (AFS-W2-08-P41, 91b1293b2)",
        (
            "intergrax/runtime/execution/agent_runtime_io.py",
            "intergrax/runtime/execution/host_runtime_config.py",
            "intergrax/runtime/execution/suspended_operation/agent_governance_reentry_grant.py",
            "intergrax/runtime/execution/worker_qualified_capability_execution_async_adapter.py",
        ),
    ),
    (
        "PR 1800 (AFS-W2-03-P7, a75edf37c)",
        ("intergrax/runtime/sandbox/unconfigured_manager.py",),
    ),
)
B1_ALL_PATHS = tuple(p for _pr, ps in B1_PATHS for p in ps)
B1_TEXT_PATHS = "; ".join(f"{pr}: " + ", ".join(ps) for pr, ps in B1_PATHS)
B1_INPUT_R4 = (
    "Counters 0 on the current or product-final revision, with no unscoped production path. "
    f"Measured by R4 at {R4_BASE[:9]} (development, read-only call of historical_evidence_invalidation_violations in "
    "tests/qualification/roadmap_replay_x/_prod_delta_disposition.py, the function behind test_replay_x_prod_delta_empty_since_dup_x, "
    "and of _prod_diff_paths minus REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS in the same module): "
    f"{len(B1_ALL_PATHS)} unscoped production paths: {B1_COUNTS['intergrax']} under intergrax/ (of {B1_DIFF_PATHS['intergrax']} diff paths), "
    f"{B1_COUNTS['agents']} under agents/ (of {B1_DIFF_PATHS['agents']}), {B1_COUNTS['applications']} under applications/ (of {B1_DIFF_PATHS['applications']}). "
    "The function returns 2 violations because it reports one path per tier root (it keeps unscoped[0], _prod_delta_disposition.py line 561); "
    "2 is the number of roots with at least one unscoped path, not the number of paths (V4-1; R3 stated 2 paths, which was wrong). "
    f"Verdict 4 counted 31 at {V4_REV[:9]}; PR 1812 (execution_admission.py) adds the 32nd. "
    f"The paths and the PR that delivered each: {B1_TEXT_PATHS}. "
    "Other workers scope paths while this record is written: the set is a measurement at one revision, not a standing fact. "
    "The path of verdict 3 (intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py) is scoped by a path-exact AFS-W2-09 row."
)
B1_OWNER_R4 = (
    "ECS-S5-31 (targeted replay and path-exact scoping; ECS-S5-30 classified the surfaces); the delivering item owner of each path names the "
    "path-exact row of its own paths (items named in the list above; PR 1782, ECS-S2-01-RP5, running, adds path-exact rows and is not merged); "
    "the paths no such row covers go to the joint revision of ECS-S6-01"
)
B1_UNBLOCK_R4 = (
    "A path-exact scoped row for each of the 32 paths (ordinary, by the delivering owner; PR 1782 adds some), then the targeted replay at one "
    "identified revision (ECS-S5-31); the paths still unscoped then go to the joint revision of ECS-S6-01; re-measure with the same function and "
    "report the count of paths, not the count of roots."
)
B5_OWNER_R4 = "ECS-S5-31 (roadmap text, after B1; ordinary work the orchestrator role assigns to the implementer role)"
B5_INPUT_R4 = (
    "Roadmap text correction: the six-replay-counters statement is on line 576 of PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md at HEAD (line 574 at the ECS-S5-36 base) and carries no revision. "
    "R4 checked governance/merge_policy/protected_paths.yaml at its base: the roadmap (docs/project/maintainers/plans/) has no entry, so it is not a protected path by the merge policy "
    "and editing its text is not an Operator act; the owner of the roadmap text is named in no record, so the orchestrator role assigns the work (R-5, R-6)."
)
S36_R4 = tuple(
    (b, B1_OWNER_R4, B1_INPUT_R4, B1_UNBLOCK_R4)
    if b == "B1"
    else (b, B5_OWNER_R4, B5_INPUT_R4, u)
    if b == "B5"
    else (b, o, i, u)
    for b, o, i, u in S36_RESTATED
)

# V4-3: the A4-040 count
SERVING_SITES = (
    "applications/attestation_demo/host/main.py",
    "applications/intergrax_assistant_application/host/main.py",
    "applications/lab_application/host/main.py",
    "applications/poc_template_application/host/main.py",
    "intergrax/applications/harness/app.py",
    "intergrax/applications/harness/external_project/app.py",
    "intergrax/cli/run.py",
)
SCAFFOLD_TEMPLATE = "intergrax/scaffold/new_application.py"
PROOF_INFRA_MAINS = (
    "proof_infrastructure/controlled_change_approval_service/__main__.py",
    "proof_infrastructure/controlled_governance_approval_service/__main__.py",
    "proof_infrastructure/controlled_project_status_service/__main__.py",
    "proof_infrastructure/controlled_security_status_service/__main__.py",
)
A4040_COUNT = (
    "Count scope (V4-3): the classification is complete for intergrax/ and applications/: 7 uvicorn.run call sites "
    f"({', '.join(SERVING_SITES)}) plus 1 template string in {SCAFFOLD_TEMPLATE} (the classification document counts 8, the gate "
    "tests/unit/architecture/test_afs_w3_23_serving_classification.py pins 7 call sites). R4 searched the whole tree (git grep) and found 4 more direct "
    f"uvicorn.run calls outside the gate roots: {', '.join(PROOF_INFRA_MAINS)}. They are not application entrypoints: the package proof_infrastructure is "
    "'Controlled proof infrastructure outside Intergrax core runtime' (its __init__.py), the services are qualification proof fixtures, and DP-19 and the "
    "A4-040 finding concern the hosting of applications. They are out of the finding's subject and are not a residual blocker of this row; they are also not "
    "classified, so the sentence 'the tree has eight direct sites' is replaced by the scope above, and the document wording ('8 sites') is a follow-up for the "
    "owner of AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md (outside the R4 write scope). If the Operator wants the proof services under the serving rule it is a "
    "change of the rule (follow-up in section 11), not a correction of this row. The older gate test_g01_direct_serving_count.py also scanned agents/ and scripts/; "
    "the newer gate does not, and neither has a call there."
)

# point 7 (verdict 4 remark R-6): rows that could close as ordinary record edits
POINT7 = {
    "EQOA-A1-021": (
        "qualification status",
        "Relabelling roadmap line 2020 (ENTERPRISE-FREEZE-CONTROL-01, 324ad07d6) from 'independently audited' to a documentation publication changes a qualification-status claim; "
        "the row is mirrored and pinned in tests/qualification/roadmap_replay_x/_historical_rows.py and in the replay stage matrix (outside the write scope), and the debt-register "
        "row EDER-F-0029 is in a path R4 may not edit. The roadmap is not a protected path (R-5); the class that stops the edit is the qualification status, plus the tests that pin the text.",
    ),
    "EQOA-A2-047": (
        "qualification status",
        "The FRZ-CTL-01 PASS rows are acceptance statuses in PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md, ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md and ARCH_FREEZE_REQUIREMENT_TRACE.md; "
        "rewording them restates a qualification status. The stale test test_r2_sec_baseline_matrix_covers_fifteen_failures is in tests (outside the write scope).",
    ),
    "EQOA-A7-013": (
        "elevated path",
        "EDER-F-0192 and EDER-D-0111 live in docs/project/maintainers/qualification/enterprise_debt_register/ (elevated, outside the write scope), and the FRZ-SEC-04 / FRZ-TEN-11 impact "
        "statement is a qualification statement. Class: elevated path (independent review, agent-mergeable; not Operator-reserved) plus a qualification statement.",
    ),
    "EQOA-A2-031": (
        "qualification status",
        "Annotating the roadmap lines that say 'FAIL retained' (575, 576, 651, 710, 2240, 2241) restates the status of the global NPSC allowlist and of the six replay counters; the lines are read by "
        "roadmap tests (closure counters, drift, mechanical exit gates) and which annotation is right is the decision of the owner of those counters, who is not named. Class: qualification status.",
    ),
    "EQOA-A4-047": (
        "requirement",
        "An ownership declaration that lists the governed scenario contract types defines what the owner is responsible for; it is an owner act, not a correction of a documented fact, "
        "and no actor is named for it (the orchestrator assigns one). Class: requirement (ownership scope), not a plain correction.",
    ),
}

V4_TABLE = (
    (
        "V4-1",
        "MEDIUM",
        "CF-S5-36-BLOCKERS B1",
        f"Re-measured at {R4_BASE[:9]}: {len(B1_ALL_PATHS)} unscoped production paths (30 under intergrax/, 0 under agents/, 2 under applications/), not 2; the function reports one path per root. Every path is listed with its PR in B1 (section 4.7) and in this record's row. Owners: the delivering items name path-exact rows (PR 1782 adds some, not merged); the rest go to the joint revision of ECS-S6-01. B1 stays a blocker.",
    ),
    (
        "V4-2",
        "MEDIUM",
        "CF-NEXUSLOOP-POSTURE",
        f"CLOSED. V3-1 and V3-7 are settled by PR 1811 ({M1811[:9]}, {R5_RECORD.rsplit('/', 2)[1]}/RECORD.md) and verified by verdict 4 (red control: 3 failed; 15 passed). R5-not-delivered and verdict-4-missing statements removed from the row, section 4.6, the V3 table (history, marked) and section 6. PRs 1811, 1800 and 1809 added to the merged-since lists they touch. PR 1809 narrows E4 of ECS-S5-13 and does not close it (section 4.9, ECS-S5-13).",
    ),
    (
        "V4-3",
        "MEDIUM",
        "EQOA-A4-040",
        "Count stated for its scope: complete for intergrax/ and applications/ (7 call sites plus 1 template string). The 4 proof_infrastructure/*/__main__.py calls were found by R4's own search; they are outside the finding's subject (qualification proof fixtures, not application entrypoints) and are not a residual of this row. The classification document wording ('8 sites') is a follow-up for its owner (section 11).",
    ),
    (
        "V4-4",
        "MEDIUM",
        "EQOA-A4-031, EQOA-A4-040",
        f"Both rows are CLOSED_WITH_RESIDUAL_BLOCKERS: the code part is verified by verdict 4. The residual is one Operator confirmation of {D01} and AF-PKG2-D02 as transcribed (or an amendment); the register rows are {TRANSCRIPTION}. This record never writes that the Operator confirmed them.",
    ),
    (
        "V4-5",
        "LOW to MEDIUM",
        "EQOA-A2-049, EQOA-A2-027",
        "The known detector miss accepted in AF-PKG2-D07 is named: the scope of NT-07 (A2-049, _trace_x_p6_restart_resume_classification.py) and of NT-04b (A2-027, _r1_silent_substitution.py) is not widened and no fixer ticket is opened. A2-049 no longer says 'Not covered: none'; the decision not to fix rests on D07, so A2-049 is CLOSED_WITH_RESIDUAL_BLOCKERS and the residual is the Operator confirmation of D07 (a transcription, not Operator-written). A2-027 stays an exact blocker and records D07 too. Decision D-07 added to section 3.2.",
    ),
)
V4_REMARKS = (
    (
        "R-1",
        "LOW",
        "Execution Engine owner (program label; the orchestrator assigns the work)",
        "GraphExecutor: assigning executor._engine after init changes the posture read but the AgentExecutor inside the strategy router stays bound to the lab engine, so a production loop accepts it (private-attribute swap). Recorded as a remark; no product change in R4.",
    ),
    (
        "R-2",
        "INFO",
        "Operator, only if it wants the limit recorded (D-2)",
        "A wrapper engine that declares production_mode and uaep_executor while delegating to a lab engine, and a subclass overriding production_mode, are accepted: the posture contract is declared-only. Not an accepted limitation until a D-2 record exists (0 recorded).",
    ),
    (
        "R-3",
        "LOW",
        "Execution Engine owner (program label; the orchestrator assigns the work)",
        "An explicit production UAEP executor without a context engine is accepted at build and fails closed at run (UAEPBlockedError, uaep_executor.py:384); the loop's own composition refuses at construction. Remark; no product change in R4.",
    ),
    (
        "R-4",
        "LOW",
        "-",
        "A4-042 closed: the .env.example comment block is true (defaults en, en-US, en-US, UTC read at import, settings.py lines 35 to 41); GlobalSettings.default_timezone has no consumer in intergrax/, which the comment does not claim for it.",
    ),
    (
        "R-5",
        "LOW",
        "-",
        "One statement for B5 and A1-021: governance/merge_policy/protected_paths.yaml, checked at the R4 base, has no entry for docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md or for plans/; the roadmap is not a protected path by the merge policy and its text is edited as ordinary work. B5 no longer says 'Operator-tier path'. What stops A1-021 and A2-031 is the qualification status of the lines, not the path.",
    ),
    (
        "R-6",
        "LOW",
        "-",
        "Owner labels such as 'DUP-X owner' or 'Memory domain owner' are program labels, not actors in role_registry.yaml (orchestrator, implementer, reviewer, independent-quality-auditor); the orchestrator role assigns the work to the implementer role. Stated in section 10 and in every program-label resolution. Point 7 below checks the five rows verdict 4 named.",
    ),
    (
        "R-7",
        "LOW",
        "-",
        "WB08: one standard for the 20 derived owners, stated in ECS-S5-22/MODULE_OWNERS.md and with a Basis column: 3 modules SOURCED_PATH (a tracked source names the path), 17 DERIVED_PACKAGE (the package intergrax.memory, owner label of EQOA-A4-029 and A4-030), 4 NOT_PLACED. The two runtime/context packages are not placed by a name alone, for the same reason. Counts unchanged: 20 owners, 4 modules need one Operator decision.",
    ),
    (
        "R-8",
        "LOW",
        "ECS-S5-13 owner (program label; the orchestrator assigns the work)",
        "LKW-2: an event refused during drain is logged and dropped (no redelivery); the in-flight count starts at handler entry, not at transport acceptance. Remark; no product change in R4.",
    ),
)

R4_FOLLOW_UP = (
    (
        "EQOA-A4-040 (V4-3)",
        "docs/project/maintainers/qualification/AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md",
        "Say '7 uvicorn.run call sites plus 1 template string' instead of '8 sites' and name the gate scope (intergrax/, applications/).",
        "tests/unit/architecture/test_afs_w3_23_serving_classification.py",
        "owner of the document (AFS-W3-23-P3); the orchestrator assigns the work",
    ),
    (
        "EQOA-A4-040 (V4-3)",
        "proof_infrastructure/*/__main__.py (4 uvicorn.run calls)",
        "Only if the Operator wants the proof services under the serving rule: classify them as proof fixtures in the classification and extend the gate roots (a rule change, not a correction).",
        "tests/unit/architecture/test_afs_w3_23_serving_classification.py",
        "Operator (rule change); otherwise none",
    ),
    (
        "CF-S5-36-BLOCKERS B1 (V4-1)",
        "the 32 paths of B1",
        "A path-exact scoped row per path in REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS by the delivering item; PR 1782 (ECS-S2-01-RP5) adds some.",
        "tests/qualification/roadmap_replay_x/ (test_replay_x_prod_delta_empty_since_dup_x)",
        "delivering items per path (list in B1); the rest ECS-S6-01 joint revision",
    ),
    (
        "CF-NEXUSLOOP-POSTURE (R-1, R-3)",
        "intergrax/runtime/nexus/graph_executor.py, intergrax/runtime/nexus/uaep/uaep_executor.py",
        "R-1: read the posture from the engine bound in the router (or build the router from the property); R-3: refuse the production UAEP executor without a context engine at build.",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
        "Execution Engine owner (program label; the orchestrator assigns the work)",
    ),
    (
        "ECS-S5-13 (R-8)",
        "applications/local_workspace_application/slack_companion/companion.py",
        "Decide whether an event refused during drain is redelivered, and count in-flight from transport acceptance.",
        "applications/local_workspace_application/tests/hosting/test_slack_companion_active_work.py",
        "ECS-S5-13 owner (program label; the orchestrator assigns the work)",
    ),
)


def apply_r4(rows):
    matrix = {
        json.loads(x)["original_id"]: json.loads(x)["canonical_owner"] for x in read(MATRIX).splitlines() if x.strip()
    }
    by = {_key(r): r for r in rows}
    need(
        len(set(B1_ALL_PATHS)) == len(B1_ALL_PATHS) == 32
        and sum(x.startswith("applications/") for x in B1_ALL_PATHS) == B1_COUNTS["applications"]
        and sum(x.startswith("intergrax/") for x in B1_ALL_PATHS) == B1_COUNTS["intergrax"],
        "B1: the path list does not add up to 32 (30 + 0 + 2)",
    )
    need(sum(B1_COUNTS.values()) == 32, "B1 counts changed")
    for rel in (
        R5_RECORD,
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py",
        "tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py",
        "tests/unit/architecture/test_afs_w3_23_serving_classification.py",
        "intergrax/runtime/sandbox/unconfigured_manager.py",
        "intergrax/applications/_shared/security_audit_trail_wiring.py",
        "applications/local_workspace_application/tests/hosting/test_slack_companion_active_work.py",
        "applications/local_workspace_application/tests/hosting/test_injected_sync_runtime_ownership.py",
        *SERVING_SITES,
        SCAFFOLD_TEMPLATE,
        *PROOF_INFRA_MAINS,
    ):
        need((ROOT / rel).exists(), f"R4: {rel} is missing")
    for p in (*SERVING_SITES, *PROOF_INFRA_MAINS):
        need("uvicorn.run(" in read(p), f"R4: {p} no longer calls uvicorn.run")
    need("uvicorn.run(" in read(SCAFFOLD_TEMPLATE), "R4: the scaffold template string moved")
    need(
        "Controlled proof infrastructure outside Intergrax core runtime" in read("proof_infrastructure/__init__.py"),
        "R4: proof_infrastructure is no longer described as outside the core runtime",
    )
    pp = read("governance/merge_policy/protected_paths.yaml")
    need(
        "PLATFORM_ENTERPRISE_COMPLETION_ROADMAP" not in pp and "maintainers/plans" not in pp,
        "R-5: the roadmap is now in protected_paths.yaml; update B5 and A1-021",
    )
    reg = read("docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md")
    for did in ("AF-PKG2-D01", "AF-PKG2-D02", "AF-PKG2-D07"):
        need(f"| {did} |" in reg and "Transcription (not Operator-written)" in reg, f"{did} row missing")

    def add_m(key, *entries):
        r = by[key]
        r["merged_since_dossier"] = [*(r.get("merged_since_dossier") or []), *entries]

    def set_verdict(key, pr, verdict, effect=None, delivered=None):
        hit = [m for m in by[key]["merged_since_dossier"] if m["pr"] == pr]
        need(len(hit) == 1, f"R4: {key} has no single merged-since entry for PR {pr}")
        hit[0]["independent_verdict"] = verdict
        if effect:
            hit[0]["effect"] = effect
        if delivered:
            hit[0]["delivered"] = delivered

    # ---- V4-2: CF-NEXUSLOOP-POSTURE CLOSED
    nl = by["CF-NEXUSLOOP-POSTURE"]
    nl["state_before_r4"] = nl["state"]
    nl["blocker_before_r4"] = nl["blocker"]
    nl["state"] = "CLOSED"
    nl["blocker"] = None
    nl.pop("owner_resolution", None)
    nl["owning_item_status_before_r4"] = nl["owning_item_status"]
    nl["owning_item_status"] = (
        "delivered by PRs 1708, 1715 and 1717; verified by the PRODV verdict (PR 1735); corrected by R2 (PR 1751), R3 (PR 1764), R4 (PR 1766), PR 1769 and R5 (PR 1811, "
        f"{M1811[:9]}, ECS-X-PRODV-R5, record {R5_RECORD}); verdict 3 (PR 1784, NOT ACCEPTED) found V3-1 and V3-7; verdict 4 (PR 1816) verified R5 and settles them"
    )
    nl["closure_basis"] = (
        f"{VERDICT_4_CITE}: V3-1 settled by PR 1811: GraphExecutor.posture_gaps covers router, retry engine, handoff coordinator, agent engine, UAEP executor and context manager; "
        "AgentEngine.production_mode and ContextManager.production_mode exist; require_production_collaborator names the gaps. Red control (UAEP and context-manager entries removed): 3 failed; "
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py and test_ecs_x_prodv_r3_posture_and_run_identity.py: 15 passed. "
        "V3-7 is pinned by test_helpers_without_a_context_copy_see_an_empty_stack (the pending id of a helper without a Context copy is lost, now a tested limitation)."
    )
    nl["closure_scope"] = (
        f"Closed at the revision of verdict 4 ({V4_REV[:9]}) for the posture propagation of the NexusLoop and its GraphExecutor roles. "
        "Remarks, no blocker: R-1 (private-attribute swap executor._engine, LOW), R-2 (declared-only wrapper contract, INFO; recorded as an accepted limitation only by a D-2 decision, none exists), "
        "R-3 (production UAEP executor without a context engine accepted at build, fails closed at run, LOW). Not covered: any posture role not listed in posture_gaps."
    )
    nl["residual_note"] = "Remarks R-1 to R-3 of verdict 4 (section 4.9); none is a blocker."
    nl["summary"] = nl["summary"].replace("in progress", "settled")
    for m in nl["merged_since_dossier"]:
        if m["pr"] == 1781:
            m["independent_verdict"] = (
                f"{VERDICT_4_CITE}: read and run (test_uaep_executor_context_assembly_posture.py, red control 3 failed, 1 passed); the V3-1 gap it left is closed by PR 1811"
            )
            m["effect"] = (
                "No state change by itself. It checked the UAEP executor's own flag only; V3-1 is settled by PR 1811 (next rows)."
            )
    add_m(
        "CF-NEXUSLOOP-POSTURE",
        _m(
            1800,
            M1800,
            "tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py",
            "AFS-W2-03-P7 (EDER-F-0141 leg b): a strict UAEP executor and the NexusLoop use UnconfiguredSandboxSessionManager (intergrax/runtime/sandbox/unconfigured_manager.py) when production_mode, instead of an unset sandbox manager.",
            f"{VERDICT_4_CITE}: listed in its check 9; no separate run",
            "No state change. The record has no sandbox posture row for the UAEP executor; the new path is unscoped in B1 (V4-1).",
        ),
        _m(
            1811,
            M1811,
            R5_RECORD,
            "ECS-X-PRODV-R5: GraphExecutor.production_mode is not posture_gaps; the gaps cover router, retry engine, handoff coordinator, agent engine, UAEP executor and context manager (V3-1); the helper-without-Context-copy limit is pinned by a test (V3-7).",
            f"{VERDICT_4_CITE}: verified (code read, red control 3 failed, 15 passed)",
            "State CLOSED_WITH_RESIDUAL_BLOCKERS to CLOSED (V4-2); the blocker is dropped.",
        ),
    )
    add_m(
        "EQOA-A4-031",
        _m(
            1800,
            M1800,
            "tests/unit/agents/test_uaep_executor_context_assembly_posture.py",
            "AFS-W2-03-P7 changed uaep_executor.py (6 lines) and the context-assembly posture test (10 lines) next to the sandbox refusal.",
            f"{VERDICT_4_CITE}: the test file ran at {V4_REV[:9]} (after PR 1800) with the red control",
            "No state change; the verified code includes this change.",
        ),
    )

    # ---- V4-4: A4-031 and A4-040 (the code is verified; the Operator confirmation is the residual)
    a431 = by["EQOA-A4-031"]
    _reblock(
        a431,
        "Verdict 4 verified the code; the authority of the decision is a transcription, so one Operator confirmation remains.",
        owner="Operator (confirms AF-PKG2-D01 as transcribed, or amends it; reserved D-4, requirement change: partial hosts stop)",
        required_input=(
            f"One Operator confirmation of {D01}: option (a), a strict or production UAEPExecutor raises UAEPBlockedError when the context engine or the LLM adapter is missing; the laboratory posture keeps the skip. "
            f"The register row is {TRANSCRIPTION}; this record does not say the Operator confirmed it. The code is verified: {VERDICT_4_CITE}: red control (if False and ... at uaep_executor.py ~384) 3 failed, 1 passed; 4 passed without the control."
        ),
        revision=V4_REV,
        unblock_route="The Operator confirms AF-PKG2-D01 as transcribed or amends it (reserved D-4); an amendment is a new requirement and reopens the row.",
    )
    a431["state_before_r4"] = a431["state"]
    a431["state"] = "CLOSED_WITH_RESIDUAL_BLOCKERS"
    a431["disposition"] = "DELIVERED_FIX"
    a431["verdict"] = "CONFIRMED_SCOPED"
    a431["verdict_covers_disposition"] = True
    a431["revision"] = V4_REV
    a431["closure_basis"] = (
        f"{VERDICT_4_CITE}: PR 1781 diff read, test_uaep_executor_context_assembly_posture.py run with a red control (3 failed, 1 passed; 4 passed without it)."
    )
    a431["closure_scope"] = (
        f"Closed for the code (UAEPExecutor with production_mode=True fails closed without a context engine or an LLM adapter) at {V4_REV[:9]}. Not covered: the authority of AF-PKG2-D01 ({TRANSCRIPTION})."
    )
    a431["summary"] = (
        "P2A line 373 had a conditional skip with no fail-closed branch (gap class G-DEC). PR 1781 (09cba1adb) delivered the fail-closed branch for production_mode=True; verdict 4 verified it. The decision AF-PKG2-D01 is a transcription: one Operator confirmation remains."
    )
    set_verdict(
        "EQOA-A4-031",
        1781,
        f"{VERDICT_4_CITE}: read and run, red control 3 failed, 1 passed",
        effect="State EXACT_BLOCKER to CLOSED_WITH_RESIDUAL_BLOCKERS: the code is verified; the Operator confirmation of AF-PKG2-D01 (a transcription) is the residual.",
    )
    a440 = by["EQOA-A4-040"]
    _reblock(
        a440,
        "Verdict 4 verified the code; the authority of the decision is a transcription, so one Operator confirmation remains.",
        owner="Operator (confirms AF-PKG2-D02 as transcribed, or amends it; reserved D-3)",
        required_input=(
            f"One Operator confirmation of AF-PKG2-D02: option (b), a rule per entrypoint class plus a count gate; strict-production paths adopt the hosted serving pattern; development and example serving is a documented limitation. "
            f"The register row is {TRANSCRIPTION}; this record does not say the Operator confirmed it. The code is verified: {VERDICT_4_CITE}: test_afs_w3_23_serving_classification.py 14 passed; red control (if False and execution_mode is ExecutionMode.STRICT in development_serving_guard.py) 3 failed, 11 passed. "
            + A4040_COUNT
        ),
        revision=V4_REV,
        unblock_route="The Operator confirms AF-PKG2-D02 as transcribed or amends it (reserved D-3); it does not gate S5 or S6.",
    )
    a440["state_before_r4"] = a440["state"]
    a440["state"] = "CLOSED_WITH_RESIDUAL_BLOCKERS"
    a440["disposition"] = "DELIVERED_FIX"
    a440["verdict"] = "CONFIRMED_SCOPED"
    a440["verdict_covers_disposition"] = True
    a440["revision"] = V4_REV
    a440["closure_basis"] = (
        f"{VERDICT_4_CITE}: PR 1780 diff read, test_afs_w3_23_serving_classification.py 14 passed, red control 3 failed, 11 passed."
    )
    a440["closure_scope"] = (
        f"Closed for the code at {V4_REV[:9]}: the serving classification and the strict-serving refusal for the 7 uvicorn.run call sites plus 1 template string in intergrax/ and applications/. "
        f"Not covered: the authority of AF-PKG2-D02 ({TRANSCRIPTION}); the 4 proof_infrastructure calls (outside the finding's subject, see the count scope)."
    )
    a440["summary"] = (
        "Governed by DP-19 (APPLICATION_HOSTING.md:585) plus the G-01 ceiling gate. PR 1780 (3b0c8e485) delivered the serving classification (7 call sites plus 1 template string), the strict-serving refusal and a count gate (AFS-W3-23-P3); verdict 4 verified it. The decision AF-PKG2-D02 is a transcription: one Operator confirmation remains. It does not gate S5 or S6."
    )
    a440["residual_note"] = A4040_COUNT
    set_verdict(
        "EQOA-A4-040",
        1780,
        f"{VERDICT_4_CITE}: read and run, 14 passed, red control 3 failed, 11 passed",
        effect="State EXACT_BLOCKER to CLOSED_WITH_RESIDUAL_BLOCKERS: the code is verified; the Operator confirmation of AF-PKG2-D02 (a transcription) is the residual.",
    )

    # ---- R-4: A4-042 closed
    a442 = by["EQOA-A4-042"]
    a442["state_before_r4"] = a442["state"]
    a442["blocker_before_r4"] = a442["blocker"]
    a442["state"] = "CLOSED"
    a442["blocker"] = None
    a442.pop("owner_resolution", None)
    a442["closure_basis"] = (
        f"{VERDICT_4_CITE}: the .env.example comment block is true against intergrax/globals/settings.py lines 35 to 41 (defaults en, en-US, en-US, UTC read at import); remark R-4."
    )
    a442["closure_scope"] = a442["closure_scope"].replace(
        "Not covered by any verdict: the .env.example comment block added by R3 (the values are unchanged).",
        "The .env.example comment block added by R3 is verified by verdict 4 (R-4); the values are unchanged. Not covered: none beyond the neutral defaults and the comment block.",
    )
    need("verified by verdict 4" in a442["closure_scope"], "A4-042 closure scope was not updated")
    a425 = by["EQOA-A4-025"]
    need(
        a425["blocker_kind"] == "residual" and not a425["residual_note"], "A4-025 residual_note changed; update V5-R5-5"
    )
    a425["residual_note"] = (
        "The ambient-environment gate (P1) records the reads under intergrax/runtime and removes none; the scan is not extended to the rest of intergrax/, agents/ and applications/, "
        "and whether AMBIENT backend, webhook and secret selection from process env is acceptable is undecided (CONFIG-X owner; see the blocker)."
    )
    a442["residual_note"] = (
        "GlobalSettings.default_timezone has no consumer in intergrax/ (verdict 4, R-4); the comment block does not claim one for it."
    )

    # ---- V4-5: A2-049 and A2-027 (AF-PKG2-D07)
    d07 = (
        "Known detector miss accepted by AF-PKG2-D07 (a transcription, not Operator-written): the detector scope of NT-07 for A2-049 "
        "(tests/qualification/trace_x/_trace_x_p6_restart_resume_classification.py) is not widened and no fixer ticket is opened; the directory-prefix path was already closed by T-IGX-077-C."
    )
    a249 = by["EQOA-A2-049"]
    need("Not covered: none." in a249["closure_scope"], "A2-049: the closure scope changed")
    a249["closure_scope"] = a249["closure_scope"].replace(
        "Not covered: none.",
        "Not covered: the known miss of the NT-07 detector scope, accepted only by the AF-PKG2-D07 transcription (the refutation itself does not rely on it).",
    )
    a249["state_before_r4"] = a249["state"]
    a249["state"] = "CLOSED_WITH_RESIDUAL_BLOCKERS"
    a249["blocker"] = {
        "owner": "Operator (confirms AF-PKG2-D07 as transcribed, or amends it; reserved D-2, accepted limitation of a finding)",
        "required_input": f"One Operator confirmation of AF-PKG2-D07. {d07} The refutation of the classifier claim does not rely on D07; the decision not to fix the miss does, and the register row is {TRANSCRIPTION}. Accepted limitations with a recorded D-2 decision stay 0.",
        "revision": R4_BASE,
        "unblock_route": "The Operator confirms AF-PKG2-D07 as transcribed or amends it (the other option is a fixer ticket, ordinary work).",
        "consuming_item": "ECS-S7-07",
    }
    a249["residual_note"] = d07
    for m in a249["merged_since_dossier"]:
        if m["pr"] == 1768:
            m["delivered"] = (
                "DW3 result CONFIRMED; not covered: the known NT-07 detector miss accepted in AF-PKG2-D07 (verdict 4, V4-5), not 'none'."
            )
            m["effect"] = "No state change at R2; at R4 the row becomes CLOSED_WITH_RESIDUAL_BLOCKERS (V4-5)."
    a227 = by["EQOA-A2-027"]
    _reblock(
        a227,
        "V4-5: AF-PKG2-D07 names this row; the known miss and its Operator confirmation are added.",
        owner=a227["blocker"]["owner"] + "; Operator (confirms AF-PKG2-D07 as transcribed, reserved D-2)",
        required_input=a227["blocker"]["required_input"]
        + " AF-PKG2-D07 (a transcription, not Operator-written) names this row: the known miss of the NT-04b detector scope (tests/qualification/tenant_x/_r1_silent_substitution.py) is accepted and not widened; the Operator confirmation is a second input.",
        unblock_route=a227["blocker"]["unblock_route"] + " The Operator confirms D07 (decision D-07).",
    )

    # ---- ECS-S5-13: PR 1809 narrows E4; verdict 4 read LKW-2 and LKW-3
    w13 = by["ECS-S5-13"]
    set_verdict(
        "ECS-S5-13",
        1739,
        f"{VERDICT_3}: verdict 3 ran test_document_store_worker_in_flight_count.py (pass) but did not read the LKW diffs. {VERDICT_4_CITE}: read the LKW-2 and LKW-3 diffs "
        "(slack_companion/companion.py, colocated_worker.py) and ran test_slack_companion_active_work.py and test_injected_sync_runtime_ownership.py: sound (red controls 3 failed and 2 failed; 10 passed). Remark R-8",
        effect="No state change; LKW-2 and LKW-3 are verified.",
    )
    add_m(
        "ECS-S5-13",
        _m(
            1809,
            M1809,
            "tests/unit/applications/test_rw_supply_host_strict_security_composition.py",
            "AFS-W2-03-P13 (EDER-D-0135): the product host composes the durable security audit trail (security_audit_trail, tenant-scoped bootstrap) in intergrax/applications/_shared/security_audit_trail_wiring.py and harness_host_runtime.py when the product flag is on; durability is that of the single evidence store.",
            f"{VERDICT_4_CITE}: listed in its check 9; no separate run",
            "No state change. It narrows E4 (EX-D6-01 / F-D6-02, D1-R017): the 'no product caller' part is met for a product host with the flag on. It does not close E4.",
        ),
    )
    nb = w13["blocker"]
    _reblock(
        w13,
        "PR 1809 narrows E4; verdict 4 verified LKW-2 and LKW-3. The text said verdict 4 would read the LKW diffs.",
        required_input=nb["required_input"]
        + f" R4: PR 1809 ({M1809[:9]}) narrows E4: the product host now composes the durable security audit trail with the product flag on, durability being that of the single evidence store. Still missing for E4: a durable audit backend with an external anchor, or an accepted 'stated host duty' text (the Operator, reserved); without either E4 stays open. E5 and the PostgreSQL A-05 contract tests (V2-5, V2-6) are unchanged. Verdict 4 verified the LKW-2 and LKW-3 corrections of PR 1739 (remark R-8: an event refused during drain is logged and dropped; the in-flight count starts at handler entry).",
        unblock_route=nb["unblock_route"].replace(
            "verdict 3 ran test_document_store_worker_in_flight_count.py (pass) but read no LKW diff of PR 1739; verdict 4 reads the LKW-2 and LKW-3 diffs of PR 1739 and runs test_slack_companion_active_work.py and test_injected_sync_runtime_ownership.py (applications/local_workspace_application/tests/hosting/).",
            "verdict 4 (PR 1816) read the LKW-2 and LKW-3 diffs of PR 1739 and ran test_slack_companion_active_work.py and test_injected_sync_runtime_ownership.py (applications/local_workspace_application/tests/hosting/): sound.",
        ),
    )
    need("verdict 4 (PR 1816) read" in w13["blocker"]["unblock_route"], "ECS-S5-13 route was not updated")

    # ---- CF-DSN-IN-ARGV: verdict 4 ran the guard
    for m in by["CF-DSN-IN-ARGV"]["merged_since_dossier"]:
        if m["pr"] == 1781:
            m["independent_verdict"] = (
                f"{VERDICT_4_CITE}: ran the guard, 28 passed; seeded control 1 failed; no other DSN-in-argv in the repository"
            )
            m["effect"] = "No state change; unchanged behaviour confirmed by verdict 4."

    # ---- V4-1 and R-5: CF-S5-36-BLOCKERS
    s36 = by["CF-S5-36-BLOCKERS"]
    s36["blockers_restated"] = [
        {"id": b, "owner": o, "input": i, "revision": "cee8531e6b5f5fafca20ce15b47c2d618cd861a4", "unblocking_input": u}
        for b, o, i, u in S36_R4
    ]
    for b in s36["blockers_restated"]:
        if b["id"] == "B1":
            b["revision"] = R4_BASE
    s36["blocker"] = {
        **s36["blocker"],
        "owner": s36["blocker"]["owner"].replace(
            "Operator (B5, roadmap text, Operator-tier path)", "ECS-S5-31 (B5, roadmap text, after B1)"
        ),
        "required_input": "Per blocker (the row's blockers_restated list, revision cee8531e6, B1 re-measured at "
        + R4_BASE[:9]
        + ", source A5_007_EXACT_BLOCKERS.md and ECS-S5-31/REQUALIFICATION_BINDINGS.md): "
        + " ".join(f"{b}: owner {o}; input: {i}; unblocking input: {u}" for b, o, i, u in S36_R4)
        + " The A2-030 parts are in EQOA-A2-030.",
    }
    need("Operator-tier" not in s36["blocker"]["owner"], "B5 still names an Operator-tier path")
    a121 = by["EQOA-A1-021"]
    need(
        "needs no Operator act" in a121["blocker"]["required_input"], "A1-021 wording changed; update the R-5 statement"
    )

    # ---- point 7: no plain correction was possible; each row records its class
    for k, (cls, why) in POINT7.items():
        r = by[k]
        r["r4_point7"] = {"result": "NOT_CLOSED_BY_R4", "class": cls, "reason": why}
        b = r["blocker"]
        r["blocker"] = {
            **b,
            "required_input": b["required_input"]
            + f" R4 check (verdict 4 remark R-6): not an edit R4 may make; class: {cls}. {why}",
        }

    # ---- area rows: recompute from the findings
    fr_by_area = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "finding":
            fr_by_area[r["work_area"]].append(r)
    for r in rows:
        if r["kind"] != "work_area" or r["work_area"] == "WB08":
            continue
        fr = fr_by_area[r["work_area"]]
        r["states"] = dict(sorted(collections.Counter(x["state"] for x in fr).items()))
        blocked = [x for x in fr if x["state"] != "CLOSED"]
        if not blocked and r["state"] != "CLOSED":
            r["state_before_r4"] = r["state"]
            r["blocker_before_r4"] = r["blocker"]
            r["state"] = "CLOSED"
            r["result"] = "closed"
            r["blocker"] = None
            r.pop("owner_resolution", None)
        elif blocked and r.get("blocker"):
            r["blocker"] = {
                **r["blocker"],
                "owner": "; ".join(sorted({x["blocker"]["owner"] for x in blocked})),
                "required_input": "Per finding row: " + ", ".join(x["finding_id"] for x in blocked),
                "consuming_item": ", ".join(sorted({x["blocker"]["consuming_item"] for x in blocked})),
            }
    # R-7: the WB08 text names the standard
    wb08 = by["WB08"]
    wb08["owner_standard"] = WB08_STANDARD
    wb08["note"] = wb08["note"] + " One standard for the owners (R-7): see the file."

    need(not orchestrator_owned_blockers(rows), f"orchestrator-owned blockers: {orchestrator_owned_blockers(rows)}")
    resolve_all(rows, matrix)
    c = collections.Counter(r["state"] for r in rows if r["kind"] == "finding")
    need(
        (c["CLOSED"], c["CLOSED_WITH_RESIDUAL_BLOCKERS"], c["EXACT_BLOCKER"]) == (15, 6, 30),
        f"R4: the finding states are not (15, 6, 30): {dict(c)}",
    )
    return rows


def render_r4(rows):
    by = {_key(r): r for r in rows}
    nl = by["CF-NEXUSLOOP-POSTURE"]
    L = [
        "",
        "### 4.9 Settlement of verdict 4 (R4)",
        "",
        f"Verdict 4 is `{VERDICT_4}` (PR 1816, head `{V4_HEAD[:9]}`, NOT ACCEPTED, bound to `{V4_REV[:9]}`); its file is merged separately and is cited here as text. R4 ran on development at `{R4_BASE[:9]}`. "
        "Statements of sections 4.6 and 4.8 about verdict 4 and about R5 are as written at R3 and are superseded by this section.",
        "",
        "| Finding | Severity | Row | What R4 did |",
        "|---|---|---|---|",
    ]
    for f, sev, row, what in V4_TABLE:
        L.append(f"| {f} | {sev} | {md_cell(row)} | {md_cell(what)} |")
    L += [
        "",
        "| Remark | Severity | Owner | Disposition |",
        "|---|---|---|---|",
    ]
    for f, sev, owner, what in V4_REMARKS:
        L.append(f"| {f} | {sev} | {md_cell(owner)} | {md_cell(what)} |")
    L += [
        "",
        f"- CF-NEXUSLOOP-POSTURE is {nl['state']} (no blocker): {nl['closure_scope']}",
        f"- B1 of CF-S5-36: {len(B1_ALL_PATHS)} unscoped production paths at `{R4_BASE[:9]}` (verdict 4: 31 at `{V4_REV[:9]}`); the paths and their PRs are in B1 of section 4.7.",
        f"- A4-040 count: {A4040_COUNT}",
        f"- A4-031 and A4-040: the code is verified; the residual is one Operator confirmation each of AF-PKG2-D01 and AF-PKG2-D02. The register rows are {TRANSCRIPTION}. No row of this record says the Operator confirmed them.",
        "- A2-049: CLOSED_WITH_RESIDUAL_BLOCKERS (AF-PKG2-D07). A2-027 stays an exact blocker and names D07 too. Accepted limitations with a recorded D-2 decision: 0.",
        "- PR 1809 (ECS-S5-13): narrows E4 (a product host with the flag on composes the durable security audit trail); E4 stays open: it needs a durable backend with an external anchor or an accepted 'stated host duty' text (the Operator, reserved). E5 and the PostgreSQL contract tests are unchanged.",
        "",
        "Point 7 (verdict 4 remark R-6): the five rows that could close as ordinary edits were checked; none closes in R4:",
        "",
        "| Row | Result | Class | Reason |",
        "|---|---|---|---|",
    ]
    for k, (cls, why) in POINT7.items():
        L.append(f"| {k} | stays {by[k]['state']} | {cls} | {md_cell(why)} |")
    return L


# ======================================================================================
# ECS-S5-27-R5 (item ECS-S5-42-FIXK): applies the Operator decisions OPD-115, OPD-124, OPD-126 and
# OPD-134..136 of OPERATOR_DECISIONS_2026-12-26.md. An accepted limitation stays a limitation; no disposition
# is turned into a fix by a decision. R5 ran no product test.
# ======================================================================================
R5_BASE = "43ffd593c3636a64ecb09d22bd88f08fbed3cbed"
OPD_RECORD = f"{CAMPAIGN}/OPERATOR_DECISIONS_2026-12-26.md"
D01_SHA = "eca4b67c5b1d844a13fad857ae4cb4bcee364bfe"
D01_TEST = "tests/unit/agents/test_uaep_executor_context_assembly_posture.py"
DV_RECORD = f"{CAMPAIGN}/ECS-S5-42/INDEPENDENT_DELTA_D01_TSG.md"
OPD_124_ASSESSMENT = f"{CAMPAIGN}/ECS-S3-05/OPD_124_IMPACT_ASSESSMENT.md"
A2_030_LIMITATION = "Accepted limitation by OPD-115 (terms of OPD-113), owner Operator; reopen when the originals are found, or the examined scope changes. It is a limitation, not a fix."


def apply_r5(rows):
    matrix = {
        json.loads(x)["original_id"]: json.loads(x)["canonical_owner"] for x in read(MATRIX).splitlines() if x.strip()
    }
    by = {_key(r): r for r in rows}
    opd = read(OPD_RECORD)
    for did in ("OPD-113", "OPD-115", "OPD-124", "OPD-126", "OPD-134", "OPD-135", "OPD-136"):
        need(f"| {did} |" in opd, f"R5: {did} row missing")
    dv = read(DV_RECORD)
    need("| A4-031 (AF-PKG2-D01, OPD-134) | VERIFIED |" in dv, "R5: the delta check of A4-031 moved")
    need("| V4-R3 (build-time refusal, F5) | VERIFIED |" in dv, "R5: the delta check of the build-time refusal moved")
    need(
        "def test_strict_posture_refuses_to_build_without_context_assembly" in read(D01_TEST),
        "R5: the negative test of the construction-time refusal is missing",
    )
    need("EDER-F-0192: `EXCEPTION_ACCEPTED` to `CLOSED_VERIFIED`" in read(OPD_124_ASSESSMENT), "R5: assessment moved")

    def close(key, decision, basis, scope, summary):
        r = by[key]
        need(r["state"] == "CLOSED_WITH_RESIDUAL_BLOCKERS", f"R5: {key} is not a residual row")
        r["state_before_r5"] = r["state"]
        r["blocker_before_r5"] = r["blocker"]
        r["state"] = "CLOSED"
        r["blocker"] = None
        r.pop("owner_resolution", None)
        r["settled_by_decision"] = decision
        r["closure_basis"] = f"{r.get('closure_basis', '')} {basis}".strip()
        r["closure_scope"] = scope
        r["summary"] = summary
        return r

    a431 = close(
        "EQOA-A4-031",
        "OPD-134",
        f"R5: OPD-134 confirms AF-PKG2-D01 and orders the refusal at construction as well; delivered by {D01_SHA[:10]} (ECS-S5-42-D01), negative test {D01_TEST}, checked by {DV_RECORD} (ECS-S5-42-DV, AI session, not an external audit).",
        "A strict or production UAEPExecutor without a context engine or an LLM adapter raises UAEPBlockedError at construction and at run; the laboratory posture keeps the skip. OPD-134: not a limitation.",
        "P2A line 373 had a conditional skip with no fail-closed branch (gap class G-DEC). PR 1781 delivered the run-time refusal, ECS-S5-42-D01 the refusal at construction; OPD-134 confirms AF-PKG2-D01.",
    )
    a431["revision"] = D01_SHA
    a440 = close(
        "EQOA-A4-040",
        "OPD-135",
        "R5: OPD-135 confirms AF-PKG2-D02: strict-production paths use the hosted serving pattern; development and example serving is a documented limitation.",
        "Closed for the serving classification and the strict-serving refusal of PR 1780. Development and example serving is a documented limitation (OPD-135, owner Operator, no reopening condition named), not a fix. The 4 proof_infrastructure calls stay outside the finding's subject.",
        "PR 1780 delivered the serving classification, the strict-serving refusal and a count gate; OPD-135 confirms AF-PKG2-D02. Development and example serving is a documented limitation.",
    )
    a440["accepted_limitation_decision"] = "OPD-135"
    a249 = by["EQOA-A2-049"]
    old_scope = a249["closure_scope"]
    marker = "accepted only by the AF-PKG2-D07 transcription (the refutation itself does not rely on it)"
    need(marker in old_scope, "R5: A2-049 closure scope changed")
    a249 = close(
        "EQOA-A2-049",
        "OPD-136",
        "R5: OPD-136 confirms AF-PKG2-D07 for the restart/resume detector as an accepted limitation.",
        old_scope.replace(
            marker,
            "accepted by the Operator (OPD-136, owner Operator; reopen when the gap lets a real defect through); the refutation itself does not rely on it",
        ),
        a249["summary"],
    )
    a249["accepted_limitation_decision"] = "OPD-136"
    a249["residual_note"] = (
        f"{a249['residual_note']} R5: OPD-136 confirms this as an accepted limitation (owner Operator; reopen when the gap lets a real defect through)."
    )

    a230 = by["EQOA-A2-030"]
    parts = []
    for p in a230["parts"]:
        if p["part"] in ("b", "d"):
            p = {
                **p,
                "state": "CLOSED",
                "disposition": "OPERATOR_ACCEPTED_LIMITATION",
                "accepted_limitation_decision": "OPD-115",
                "owner": "Operator",
                "required_input": "none",
                "unblock_route": f"A rerun does not restore the files or prove the missing run. {A2_030_LIMITATION}",
                "detail": f"{p['detail']} R5: {A2_030_LIMITATION}",
            }
        parts.append(p)
    a230["parts"] = parts
    part_c = next(p for p in parts if p["part"] == "c")
    a230["state_before_r5"] = a230["state"]
    a230["summary"] = (
        "Part (a) is closed; parts (b) and (d) are accepted limitations (OPD-115); part (c) is an exact blocker (see the parts table)."
    )
    _reblock(
        a230,
        "R5: OPD-115 accepts parts b and d as a limitation; only part c is left.",
        owner="ECS-S5-31 (part c)",
        required_input=f"Part c (campaign item, not an Operator input): {part_c['required_input']}",
        unblock_route=f"Part c: {part_c['unblock_route']}",
    )
    a230["blocker_before_r5"] = a230["blocker_superseded_r2"]

    def note(key, text):
        r = by[key]
        need(r["state"] == "EXACT_BLOCKER", f"R5: {key} is not an exact blocker")
        r["decision_note_r5"] = text
        r["blocker"] = {**r["blocker"], "required_input": f"{r['blocker']['required_input']} R5: {text}"}

    note(
        "EQOA-A7-013",
        "OPD-124 orders the closure of EDER-F-0192 and EDER-D-0111 on the elevated path with a FRZ-SEC-04 / FRZ-TEN-11 impact assessment. The assessment is ECS-S3-05/OPD_124_IMPACT_ASSESSMENT.md (no change to either row; it is not an independent audit). "
        "Its proposals are not applied: in the debt register EDER-F-0192 stays EXCEPTION_ACCEPTED (not a closure) and EDER-D-0111 CLOSED_VERIFIED; the non-author confirmation and the EX-D6-04 decision are still missing. The decision does not close this row.",
    )
    note(
        "EQOA-A7-028",
        "OPD-126 names A7-028 in its subject, but its text decides OD-EBH5-03, OD-EBH5-05, OD-EBH6-ADR-* and F02-14 and states no EBH-7 decision; this row is not closed by it. Its F02-14 part contradicts the recorded withdrawal (OD-AF-26 R5, OD-AF-35 O8) and waits for the Operator; it is not resolved here.",
    )

    fr_by_area = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "finding":
            fr_by_area[r["work_area"]].append(r)
    for r in rows:
        if r["kind"] != "work_area" or r["work_area"] == "WB08":
            continue
        fr = fr_by_area[r["work_area"]]
        r["states"] = dict(sorted(collections.Counter(x["state"] for x in fr).items()))
        blocked = [x for x in fr if x["state"] != "CLOSED"]
        if not blocked and r["state"] != "CLOSED":
            r["state_before_r5"] = r["state"]
            r["blocker_before_r5"] = r["blocker"]
            r["state"] = "CLOSED"
            r["result"] = "closed"
            r["blocker"] = None
            r.pop("owner_resolution", None)
        elif blocked and r.get("blocker"):
            r["blocker"] = {
                **r["blocker"],
                "owner": "; ".join(sorted({x["blocker"]["owner"] for x in blocked})),
                "required_input": "Per finding row: " + ", ".join(x["finding_id"] for x in blocked),
                "consuming_item": ", ".join(sorted({x["blocker"]["consuming_item"] for x in blocked})),
            }

    need(not orchestrator_owned_blockers(rows), f"orchestrator-owned blockers: {orchestrator_owned_blockers(rows)}")
    resolve_all(rows, matrix)
    c = collections.Counter(r["state"] for r in rows if r["kind"] == "finding")
    need(
        (c["CLOSED"], c["CLOSED_WITH_RESIDUAL_BLOCKERS"], c["EXACT_BLOCKER"]) == (18, 3, 30),
        f"R5: the finding states are not (18, 3, 30): {dict(c)}",
    )
    return rows


def render_r5(rows):
    by = {_key(r): r for r in rows}
    return [
        "",
        "### 4.10 Operator decisions applied (R5)",
        "",
        f"Source `{OPD_RECORD}`; R5 ran on development at `{R5_BASE[:9]}` and ran no product test. Statements of sections 4.9 and 1 (R4) about one missing Operator confirmation for A4-031, A4-040 and A2-049 are superseded by this section.",
        "",
        "| Row | Decision | State now | Effect |",
        "|---|---|---|---|",
        f"| EQOA-A4-031 | OPD-134 | {by['EQOA-A4-031']['state']} | {md_cell(by['EQOA-A4-031']['closure_scope'])} |",
        f"| EQOA-A4-040 | OPD-135 | {by['EQOA-A4-040']['state']} | {md_cell(by['EQOA-A4-040']['closure_scope'])} |",
        f"| EQOA-A2-049 | OPD-136 | {by['EQOA-A2-049']['state']} | {md_cell(by['EQOA-A2-049']['closure_scope'])} |",
        f"| EQOA-A2-030 parts b, d | OPD-115 | {by['EQOA-A2-030']['state']} | {md_cell(A2_030_LIMITATION)} Part c keeps its blocker. |",
        f"| EQOA-A7-013 | OPD-124 | {by['EQOA-A7-013']['state']} | {md_cell(by['EQOA-A7-013']['decision_note_r5'])} |",
        f"| EQOA-A7-028 | OPD-126 | {by['EQOA-A7-028']['state']} | {md_cell(by['EQOA-A7-028']['decision_note_r5'])} |",
        "",
        "- A7-027 has no row in this record. AF-PKG2-D07 also names A2-027 (the NT-04b detector); OPD-136 states only the A2-049 detector, so A2-027 keeps its blocker unchanged.",
    ]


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
        "accepted_limitations_with_d2_record": sum(bool(r.get("accepted_limitation_decision")) for r in f),
        "accepted_limitation_parts": [
            f"{r['finding_id']} {p['part']}"
            for r in f
            for p in r.get("parts") or []
            if p.get("accepted_limitation_decision")
        ],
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
        f"- **Settled versus blocked (R5, base `{R5_BASE[:9]}`; the counts were first stated by R1 at `{R1_BASE[:9]}`):** {counts_statement(summ['settled'])}",
        f"- Refresh against development at `{REFRESH_BASE[:9]}`: rows whose facts changed are listed in sections 4.4 and 4.5. R1 (ECS-S5-27-R1, base `{R1_BASE[:9]}`) changed the state of CF-DSN-IN-ARGV and CF-NEXUSLOOP-POSTURE (EXACT_BLOCKER to CLOSED_WITH_RESIDUAL_BLOCKERS) and CF-DW1-LOG-PATHS (EXACT_BLOCKER to CLOSED); no finding row of the 51 changed state. Operator decisions are in section 3.2, ordinary owner work in 3.3.",
        f"- R4 (ECS-S5-27-R4, base `{R4_BASE[:9]}`) settled verdict 4 (section 4.9): CF-NEXUSLOOP-POSTURE and EQOA-A4-042 are CLOSED; EQOA-A4-031 and EQOA-A4-040 moved from EXACT_BLOCKER to CLOSED_WITH_RESIDUAL_BLOCKERS (code verified, one Operator confirmation each of a transcribed decision); EQOA-A2-049 moved from CLOSED to CLOSED_WITH_RESIDUAL_BLOCKERS (AF-PKG2-D07). Finding states: CLOSED 15, CLOSED_WITH_RESIDUAL_BLOCKERS 6, EXACT_BLOCKER 30. B1 states 32 unscoped production paths, not 2.",
        f"- Operator-accepted limitations with a recorded D-2 decision: {summ['accepted_limitations_with_d2_record']} finding rows (EQOA-A4-040: OPD-135; EQOA-A2-049: OPD-136) and {len(summ['accepted_limitation_parts'])} parts of EQOA-A2-030 (OPD-115). A limitation is not a fix. A row labelled as an accepted limitation without that decision is an exact blocker owned by the Operator (EQOA-A1-012).",
        f"- R5 (base `{R5_BASE[:9]}`) applied Operator decisions (section 4.10): EQOA-A4-031, EQOA-A4-040 and EQOA-A2-049 are CLOSED; finding states: CLOSED 18, CLOSED_WITH_RESIDUAL_BLOCKERS 3, EXACT_BLOCKER 30.",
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
    for p in next(r for r in f if r["finding_id"] == "EQOA-A2-030")["parts"]:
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
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])} | {md_cell(r['blocker']['owner']) if r['blocker'] else 'no blocker'} | {md_cell(e['reason'])} |"
            )
        if r.get("blocker_superseded_r1"):
            e = r["blocker_superseded_r1"]
            new = md_cell(r["blocker"]["owner"]) if r["blocker"] else "no blocker"
            L.append(
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])} | {new} | {md_cell(e['reason'])} |"
            )
        for e in r.get("superseded") or []:
            L.append(
                f"| {key} | owner: {md_cell(e['owner'])}; input: {md_cell(e['required_input'])}; route: {md_cell(e['unblock_route'])}; open: {md_cell(e['open'])} | {md_cell(r['blocker']['owner']) if r['blocker'] else 'no blocker'} | {md_cell(e['reason'])} |"
            )
    L += [
        "",
        "### 4.6 CF-NEXUSLOOP-POSTURE and ECS-S5-19-C01 at the refresh",
        "",
        f"- CF-NEXUSLOOP-POSTURE: PRs 1708 (`{M1708[:9]}`), 1715 (`{M1715[:9]}`) and 1717 (`{M1717[:9]}`) delivered the posture propagation; the engine refusal is traced (agent_engine.py, test_engine_refuses_the_agent_at_execution_fail_closed). At the R1 base the row was CLOSED_WITH_RESIDUAL_BLOCKERS with no independent verification and R1 did not run the product tests; both statements are superseded by section 4.7.",
        "- EQOA-A4-015 stays an exact blocker; at R2 only rows 8 and 46 remain (section 4.7). At the R1 base class-R rows were still open (production_mode default False, checked in code): rows 16 and 19 (step_kernel.py:118, uaep_step_bridge.py:260), 20 and 21 (context_manager.py:239, uaep_assemble.py:66), 37 and 38 (classifier defaults), 8 and 46 (events/store.py:57, task_memory/store.py:54), registry defaults 33 and 41. PRs 1708, 1715 and 1717 narrowed the finding; they did not settle all of it.",
        f"- ECS-S5-19-C01: unchanged at `{REFRESH_BASE[:9]}` ({C01_SITE[0]}:{C01_SITE[1]}).",
        "",
    ]
    L += render_r2(rows)
    L += render_r3(rows)
    L += render_r4(rows)
    L += render_r5(rows)
    L += [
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
        "- ECS-S5-13 residua merged by #1692 (ab8f14013) are covered by INDEPENDENT_VERDICT_2.md (PASS WITH FINDINGS at 4a143eb83); PR 1725 (b1d6fa20b, A-07 for LKW) is covered by the PRODV verdict (#1735) and corrected by R1 (#1739); E4, E5 and the PostgreSQL contract test are open (section 4.7). Not claimed as closed.",
        "- The AFS-W2-09 tenant record (#1704) has no verdict file in the repository; it narrows evidence on five rows and closes none.",
        "- The independent verdicts of this dossier are INDEPENDENT_VERDICT.md (first), INDEPENDENT_VERDICT_2.md (NOT ACCEPTED, stale record), INDEPENDENT_VERDICT_3.md (NOT ACCEPTED, V3-1..V3-7) and INDEPENDENT_VERDICT_4.md (PR 1816, NOT ACCEPTED on 65338a36b, V4-1..V4-5, merged separately; R4 settles them in section 4.9). The record as refreshed by R4 has no verdict yet; ECS-S5-27 is not accepted until a later verdict covers it.",
        "- R2 did not run any product test; every run quoted for R2 rows is the one in the cited verdict file (DW3 at 95d52d254, PRODV, N2-V, V2).",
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
        "Every blocker owner label resolves to a role, a task, a reserved authority or a register owner. No record names a person or a session; `assigned_by` states who assigns the work. Program labels (for example 'DUP-X owner', 'Memory domain owner') are not actors in role_registry.yaml (roles: orchestrator, implementer, reviewer, independent-quality-auditor): the orchestrator role assigns the work to the implementer role (verdict 4, R-6). A label that does not resolve fails the build.",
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
    L += [
        f"| {a} | {md_cell(b)} | {md_cell(c)} | {md_cell(d)} | {md_cell(e)} |"
        for a, b, c, d, e in (*R1_FOLLOW_UP, *R4_FOLLOW_UP)
    ]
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
        OUT_OWNERS: render_module_owners(),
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
