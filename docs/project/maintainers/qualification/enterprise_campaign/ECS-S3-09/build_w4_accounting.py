# ruff: noqa: E501
"""Build the ECS-S3-09 W4 accounting record from committed inputs only (no decision, no verdict is made here).

Run from the repository root: uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/build_w4_accounting.py
Writes W4_ACCOUNTING.jsonl (one row per R13 finding), W4_ACCOUNTING_SUMMARY.json and W4_ACCOUNTING_RECORD.md
next to this script.

Dispositions come from the S3-05 / S3-06 JSONL files and, for the Markdown-only records (S3-01..04, 07, 08),
from a fixed table whose anchor text must exist in the cited record. A missing input becomes a blocker.
"""

import collections
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
QUAL = "docs/project/maintainers/qualification"
CAMPAIGN = f"{QUAL}/enterprise_campaign"
EQO = f"{QUAL}/enterprise_quality_oversight"
SPEC = "docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md"
ACCOUNTING = f"{EQO}/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl"
MATRIX = f"{EQO}/eqo_closure/EQO_A_REM_MASTER_FINDING_MATRIX.jsonl"
FINDINGS = f"{EQO}/campaign_a/findings/FINDINGS.jsonl"
OBLIGATIONS = f"{EQO}/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_AUTHORIZED_DOC_BATCH_REUSE.json"
S3_01 = f"{CAMPAIGN}/ECS-S3-01/EVIDENCE.md"
S3_02 = f"{CAMPAIGN}/ECS-S3-02/EVIDENCE.md"
S3_03 = f"{CAMPAIGN}/ECS-S3-03/ECS-S3-03_EVIDENCE.md"
S3_04 = f"{CAMPAIGN}/ECS-S3-04/ECS-S3-04_EVIDENCE.md"
S3_05 = f"{CAMPAIGN}/ECS-S3-05/ECS_S3_05_DISPOSITIONS.jsonl"
S3_06 = f"{CAMPAIGN}/ECS-S3-06/ECS_S3_06_DECISIONS.jsonl"
S3_07 = f"{CAMPAIGN}/ECS-S3-07/ECS-S3-07_EVIDENCE.md"
S3_07_AUD = f"{CAMPAIGN}/ECS-S3-07/V_AUD_INDEPENDENT_VERIFICATION.md"
S3_08 = f"{CAMPAIGN}/ECS-S3-08/ECS-S3-08_NONE_JUSTIFICATIONS.md"
S3_08_AUD = f"{CAMPAIGN}/ECS-S3-08/V_AUD_INDEPENDENT_VERIFICATION.md"
S3_09_AUD = f"{CAMPAIGN}/ECS-S3-09/W4_INDEPENDENT_VERDICTS_S3_09.md"
# Independent verdict 7: per-row findings on the rows changed by closure corrections (table of its own, short ids).
S3_09_V7 = f"{CAMPAIGN}/ECS-S3-09/INDEPENDENT_VERDICT_7.md"
V7_SECTION = "## Per-row findings: the 13 changed W4 rows"
# Independent verdict 8: per-row findings on the rows changed by PR 1713 (same table shape, first word of the verdict cell).
S3_09_V8 = f"{CAMPAIGN}/ECS-S3-09/INDEPENDENT_VERDICT_8.md"
V8_SECTION = "## Per-row findings: the changed W4 rows"
# Independent verdict 9: per-row verdicts on the 16 rows changed since verdict 8 (short ids, verdict word CONFIRMED or CONFIRMED_SCOPED).
S3_09_V9 = f"{CAMPAIGN}/ECS-S3-09/INDEPENDENT_VERDICT_9.md"
V9_SECTION = "## 2. Per-row verdicts"
V9_ROWS = (
    "EQOA-A1-011",
    "EQOA-A2-015",
    "EQOA-A2-029",
    "EQOA-A2-044",
    "EQOA-A2-046",
    "EQOA-A3-017",
    "EQOA-A4-011",
    "EQOA-A5-006",
    "EQOA-A7-008",
    "EQOA-A7-010",
    "EQOA-A7-014",
    "EQOA-A7-015",
    "EQOA-A7-018",
    "EQOA-A7-023",
    "EQOA-A7-034",
    "EQOA-A8-014",
)
# Independent verdicts 10 and 11 (advisory reviews, not a G6 pass): the rows changed by the decisions of 2026-12-26, then
# the three rows repaired after verdict 10. Both judge the row as recorded; a confirmed blocker stays a blocker.
S3_09_V10 = f"{CAMPAIGN}/ECS-S3-09/INDEPENDENT_VERDICT_10.md"
V10_SECTION = "## 2. Verdicts per row"
V10_ROWS = (
    "EQOA-A1-011",
    "EQOA-A2-015",
    "EQOA-A2-029",
    "EQOA-A2-033",
    "EQOA-A2-044",
    "EQOA-A2-046",
    "EQOA-A3-001",
    "EQOA-A7-027",
)
S3_09_V11 = f"{CAMPAIGN}/ECS-S3-09/INDEPENDENT_VERDICT_11.md"
V11_SECTION = "## 1. Verdicts"
V11_ROWS = ("EQOA-A2-033", "EQOA-A3-001", "EQOA-A7-027")
V11_REVIEWED_REVISION = "487de7d06770520aa8b2f76e243be83a57e5818a"
# Text changed after verdict 11 because of its own finding: (finding id, sha256 of the judged blocker text, change).
V11_TEXT_EDITS = {
    "EQOA-A2-033": (
        "N-1",
        "916769ad0dc667cf9e5e6ae6cb09b1f1406c2a662c5b6c34ca694fedd972db57",
        "the route now says that EDER-D-0161 (F02-14) is recorded only after the Operator's answer asked in EQOA-A7-027",
    ),
}
# The scope of each CONFIRMED_SCOPED verdict 9, short; the verdict's own basis cell stays on the row as well.
V9_ARCH_FREEZE_SCOPE = (
    "the closing criterion is text relayed from the ARCH-FREEZE orchestrator; no tracked record of that confirmation "
    "exists, so the criterion is the producer's relayed text, not a verified agreement (verdict 9, V9-2)"
)
V9_SCOPE = {
    "EQOA-A3-017": "owner PDC-X and the condition are taken from tracked pre-decision records; the record does not show that the Operator's package carried exactly these two items; amend the row if the Operator meant another owner or condition (V9-3)",
    "EQOA-A4-011": V9_ARCH_FREEZE_SCOPE,
    "EQOA-A5-006": "counted as SETTLING_OWNER_DECISION for the decision only; 10 of 23 stages are still incomplete and the closure of the finding is not reached; the stage lists rest on a file-name heuristic with a stated basis per path (V9-4)",
    "EQOA-A7-008": V9_ARCH_FREEZE_SCOPE,
    "EQOA-A7-010": V9_ARCH_FREEZE_SCOPE,
    "EQOA-A7-014": V9_ARCH_FREEZE_SCOPE,
    "EQOA-A7-015": V9_ARCH_FREEZE_SCOPE,
    "EQOA-A7-018": V9_ARCH_FREEZE_SCOPE,
    "EQOA-A7-023": V9_ARCH_FREEZE_SCOPE
    + "; the blocker may be partly stale (the verdict did not check whether PR 2022 touches an entry of this row)",
    "EQOA-A8-014": "executed for the decision as worded; intergrax/runtime/runtime_intelligence has no parent domain recorded in any A8 domain row, so not every package has a recorded parent domain (V9-4)",
}
# Verdict 7 rows whose CONFIRMED hides a condition; the condition is the verdict's own basis cell, shown on the row.
V7_CONDITION_ROWS = ("EQOA-A3-017", "EQOA-A8-005", "EQOA-A8-008")
# Blocker wording edited after verdict 8 reviewed it: sha256 of the blocker text verdict 8 reviewed (subject revision 4a086ab).
V8_REVIEWED_REVISION = "4a086ab3cda3d7b094ca8875f91498e412e62832"
V8_TEXT_EDITS = {
    "EQOA-A7-034": (
        "V8-2",
        "8507e1f37159d60340067a48f9a4d218da021ecfb079fa4a7127c0246c5ec802",
        "the unblock input now states what severity_rating_log.jsonl shows: Operator confirmation of the proposed HIGH ratings and an owner restatement of the rows kept UNRATED",
    ),
    "EQOA-A3-001": (
        "V8-5",
        "4cc930661ad7c8239a10c7dacda4b8e8e8661e6474565e7c31757237f303ec42",
        "the blocker now names all eight off-vocabulary status cells instead of five and 'and others'",
    ),
}
# Append-only producer corrections (rows rejected or unverified by the last independent verdicts).
S3_09_CLOSURES = f"{CAMPAIGN}/ECS-S3-09/W4_CLOSURE_CORRECTIONS.jsonl"
# One check per exact blocker of a W4-routed row: revision, reserved decision or external input, owner, unblocker.
S3_09_BLOCKER_CHECK = f"{CAMPAIGN}/ECS-S3-09/W4_BLOCKER_CHECK.jsonl"
S3_09_ROUTE_BLOCKER_CHECK = f"{CAMPAIGN}/ECS-S3-09/W4_ROUTE_BLOCKER_CHECK.jsonl"
# Operator decisions accepted on 2026-12-14 (OPD record): the only authority for the rows applied in S3_09_OPD.
OPD_SOURCE = f"{CAMPAIGN}/OPERATOR_DECISIONS_2026-12-14.md"
S3_09_OPD = f"{CAMPAIGN}/ECS-S3-09/W4_OPERATOR_DECISION_APPLICATION.jsonl"
# Operator decisions accepted on 2026-12-26: a second, later application layer; the earlier state stays superseded.
OPD_1226_SOURCE = f"{CAMPAIGN}/OPERATOR_DECISIONS_2026-12-26.md"
S3_09_OPD_1226 = f"{CAMPAIGN}/ECS-S3-09/W4_OPERATOR_DECISION_APPLICATION_2026_12_26.jsonl"
OPD_1226_KEY = "opd_application_2026_12_26"
# The state each layered row had before its first layer, as first recorded. A dispositions file is rewritten by later
# decisions; reading the earlier state from it would rewrite history (finding A-1 of the S3-05 final check).
S3_09_FROZEN_BASE = f"{CAMPAIGN}/ECS-S3-09/W4_FROZEN_BASE.jsonl"
OPD_ALLOWED_EFFECTS = (
    "DECISION_APPLIED_REMAINDER_OPEN",
    "ACCEPTED_LIMITATION",
    "LIMITATION_ACCEPTED_CONDITION_OPEN",
    "OWNER_ARCH_FREEZE_CRITERION_OPEN",
    "SEVERITY_CONFIRMED_ASSESSMENT_ORDERED",
    "AUDIT_DELIVERED_FACT_OPEN",
    "DECISION_SETTLED_DOCUMENT_CHANGE_OPEN",
)
CHECK_FIELDS = (
    "revision_checked",
    "input_class",
    "label",
    "required_input",
    "owner",
    "consulted",
    "unblock_route",
    "evidence_file",
    "consumer",
    "doable_work_check",
)
EQOA_DECISIONS = "docs/project/maintainers/qualification/eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md"
FREEZE_CONSUMER = "ECS-S7-07"
CONSUMERS = ("ECS-S3-12", "ECS-S3-14", "ECS-S7-07")

W4_TASKS = tuple(f"ECS-S3-0{n}" for n in range(1, 9))
S5_TASKS = ("ECS-S5-03", "ECS-S5-34", "ECS-S5-35", "ECS-S5-36", "ECS-S5-37", "ECS-S5-40")

# finding -> (disposition, source record, anchor that must be present in it)
MARKDOWN_DISPOSITIONS = {
    "EQOA-A3-018": ("CLOSED_WITH_EVIDENCE", S3_01, "**CLOSED_WITH_EVIDENCE at the base revision of this PR**"),
    "EQOA-A4-018": ("DELIVERED_FIX", S3_02, "## EQOA-A4-018 disposition\n\nDelivered fix:"),
    "EQOA-A6-005": ("DELIVERED_FIX", S3_03, "## A6-005 disposition\n\nDELIVERED_FIX:"),
    "EQOA-A6-008": ("CLOSED_WITH_EVIDENCE", S3_04, "## A6-008 disposition\n\nCLOSED_WITH_EVIDENCE"),
    "EQOA-A2-035": ("REQUALIFICATION_RUN_PASS", S3_07, "**EQOA-A2-035: requalification run PASS**"),
    "EQOA-A0-008": ("DEFECT_RECORD_D_S3_07_A", S3_07, "**EQOA-A0-008: DEFECT D-S3-07-A.**"),
    "EQOA-A3-013": ("DEFECT_RECORD_D_S3_07_B", S3_07, "**EQOA-A3-013 and EQOA-A5-011: DEFECT D-S3-07-B.**"),
    "EQOA-A5-011": ("DEFECT_RECORD_D_S3_07_B", S3_07, "**EQOA-A3-013 and EQOA-A5-011: DEFECT D-S3-07-B.**"),
    "EQOA-A3-030": ("EXACT_BLOCKER", S3_07, "**EQOA-A3-030: EXACT BLOCKER (partial run only).**"),
    **{
        finding: ("JUSTIFIED_NO_ACTION", S3_08, f"### {finding} (INFO")
        for finding in ("EQOA-A1-007", "EQOA-A1-016", "EQOA-A2-013", "EQOA-A4-008", "EQOA-A5-013")
    },
}


ROADMAP = "docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
CHECKLIST = f"{QUAL}/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"
TICKETS = "governance/tickets"
FC1 = (f"{CAMPAIGN}/ECS-S5-02/EVIDENCE.md", f"{TICKETS}/T-IGX-043-A.md")
FC2 = (f"{CAMPAIGN}/ECS-S5-08/EVIDENCE.md", f"{TICKETS}/T-IGX-043-B.md")
HOST_RESOLVER = (f"{CAMPAIGN}/ECS-S5-04/EVIDENCE.md", f"{TICKETS}/T-IGX-043-H.md")
FC3_NOTE = "Fail-closed selectors delivered (T-IGX-043-C), tests pass on this change; residuals of its closure review (GR3/GR5 patch ineffective, scaffolds pass notification_adapter=None, G6 audit not done, OpenCV OCR placeholder provenance) are settled in ECS-S7-07."
LABELLED = "Closure basis labelled in roadmap section 2.6; register rows are disposed by ECS-S3-15."
OWNED = "Domain ownership recorded in roadmap section 2.6."
VALIDATORS_D5 = "Live branch settings and the C9 activation are Operator-reserved (D-5). Unblocks: the Operator applies the settings and records the activation."


def executed(task, note, *evidence):
    return {"state": "EXECUTED", "task": task, "note": note, "evidence": list(evidence), "blocker": None}


def routed(task, note, *evidence):
    return {"state": "ROUTED", "task": task, "note": note, "evidence": list(evidence), "blocker": None}


def blocked(note, needed, owner, *evidence):
    return {
        "state": "EXACT_BLOCKER",
        "task": "ECS-S7-07",
        "note": note,
        "evidence": list(evidence),
        "blocker": {"text": needed, "owner": owner},
    }


# Consequence of each recorded owner decision that names no ECS task in its S3-06 record.
CONSEQUENCE_ROUTES = {
    "EQOA-A0-006": executed(
        "ECS-S3-09",
        "The ECAP executable exists with its test.",
        "scripts/qualification/ecap_section_2c_gate.py",
        "tests/unit/qualification/test_ecap_section_2c_gate.py",
    ),
    "EQOA-A2-022": executed("ECS-S3-09", "Roadmap states the PROD-Q parent OPEN for the live slice.", ROADMAP),
    **{
        f"EQOA-{n}": executed("ECS-S3-09", LABELLED, ROADMAP)
        for n in ("A2-008", "A2-020", "A2-041", "A2-042", "A2-048", "A2-050")
    },
    "EQOA-A5-009": executed(
        "ECS-S3-09",
        "Both envelope documents are labelled pre-D7.",
        f"{QUAL}/DIST_SCALE_X_CAPACITY_ENVELOPE.md",
        f"{QUAL}/DIST_SCALE_X_FAILURE_ENVELOPE.md",
    ),
    "EQOA-A3-016": executed(
        "ECS-S5-03",
        "Agent seams inverted, the gate passes on the current tree (ECS-S5-33), historical bypass claims are labelled in roadmap section 2.6.",
        f"{CAMPAIGN}/ECS-S5-03/EVIDENCE.md",
        f"{CAMPAIGN}/ECS-S5-33/GATE_RUN_RECORD.md",
        ROADMAP,
    ),
    "EQOA-A4-009": executed("ECS-S5-02", "Router fallback fails closed (FC-1).", *FC1),
    "EQOA-A4-024": executed("ECS-S5-02", "Ambient store selection fails closed (FC-1).", *FC1),
    **{f"EQOA-{n}": executed("ECS-S5-08", "Wiring fails closed (FC-2).", *FC2) for n in ("A4-030", "A4-035", "A4-036")},
    "EQOA-A4-032": executed(
        "ECS-S5-08",
        "FC-2 wiring fails closed; the guardrail leg is covered by its FC-3 test.",
        *FC2,
        "tests/unit/integrations/providers/llm_guardrail/test_fc3_guardrail_fail_closed.py",
    ),
    "EQOA-A4-016": executed("ECS-S5-04", "One host LLM resolver.", *HOST_RESOLVER),
    "EQOA-A8-003": executed("ECS-S5-04", "Profile models are projected from one source.", *HOST_RESOLVER),
    "EQOA-A4-017": executed(
        "ECS-S3-09", FC3_NOTE, f"{TICKETS}/T-IGX-043-C.md", "tests/unit/model_inference/test_fc3_vision_fail_closed.py"
    ),
    "EQOA-A4-019": executed(
        "ECS-S3-09",
        FC3_NOTE,
        f"{TICKETS}/T-IGX-043-C.md",
        "tests/unit/rag/embedding/test_fc3_embedding_selector_fail_closed.py",
        "tests/unit/rag/vectorstore/test_fc3_vectorstore_selector_fail_closed.py",
        "tests/unit/runtime/notifications/test_fc3_notification_selector_fail_closed.py",
        "tests/qualification/config_x/test_config_x_fc3_vendor_slug_defaults.py",
    ),
    **{f"EQOA-{n}": executed("ECS-S3-09", OWNED, ROADMAP) for n in ("A4-012", "A4-013", "A8-004", "A8-021")},
    "EQOA-A2-034": routed(
        "ECS-S7-07",
        "C5/C8 and R-P7-04/06 recorded in roadmap section 2.6; the R-P8-01 re-verification at the freeze SHA is open.",
        ROADMAP,
    ),
    "EQOA-A7-036": routed("ECS-S3-12", "One owner row per carry-forward chain, PDC-X D7 drain-seam R014 first."),
    "EQOA-A8-013": blocked(
        "Section 2.6 records ownership only for the domains it names; the maturity claims of unmapped packages have no roadmap or FRZ link.",
        "Roadmap stage or FRZ mapping for each unmapped package claiming maturity (B7). Unblocks: the ARCH-FREEZE mapping record.",
        "ARCH-FREEZE",
        ROADMAP,
    ),
    "EQOA-A2-040": blocked(
        "G-SKILL scoped limitation recorded in roadmap section 2.6.",
        "SKILL-X scope wording and report rows are open; no independent exact-SHA evidence. Unblocks: SKILL-X owner wording and report rows.",
        "SKILL-X owner",
        ROADMAP,
    ),
    "EQOA-A2-037": blocked("Validator hardening is separate from the live setting.", VALIDATORS_D5, "Operator"),
    "EQOA-A2-038": blocked(
        "PT-E05 role separation is implemented and tested.",
        "RB-2 re-pin and the S1.5a review are not recorded; live branch settings are Operator-reserved (D-5). Unblocks: both records and the Operator setting.",
        "Operator",
        "tests/unit/governance/test_e05_role_separation_identity.py",
    ),
    "EQOA-A6-002": blocked(
        "Ticket approval validators are retired (PR #1345), so there is nothing left to harden there.",
        VALIDATORS_D5,
        "Operator",
    ),
    "EQOA-A6-006": blocked(
        "PT-E03 semantic gate content delivered (T-IGX-182-A).",
        "The DP-66 automation under .github is not delivered. Unblocks: an Operator-authorized .github change.",
        "Operator",
        "tests/qualification/ent_audit_x/acceptance/test_e03_debt_gate_content.py",
    ),
    "EQOA-A3-007": blocked(
        "Nothing is LIVE before the repository-owner actions (DP-64).",
        "Ruleset, boundary-gates addition and both trials on main (D-5). Unblocks: the repository owner performs and records them.",
        "Operator (repository owner)",
    ),
    "EQOA-A3-008": executed(
        "ECS-S3-09",
        "PLG-03..08, BND-06, OWN-04 and TYP-05 are recorded as architecture-scoped ARCH-FREEZE conditions; no status change.",
        CHECKLIST,
        EQOA_DECISIONS,
    ),
    "EQOA-A3-010": executed(
        "ECS-S3-09",
        "TYP-01/03 are architecture-scoped; the Q2-D2 debt is repaired (ffc1d9485, 2fbd21617) and recorded in both rows; no status change.",
        CHECKLIST,
        "intergrax/runtime/nexus/nexus_loop.py",
        "tests/qualification/ebh_6/test_ebh_6_q2d2_dual_path.py",
    ),
    "EQOA-A3-022": executed(
        "ECS-S3-09",
        "SEC-04..06 are split into architecture and live sub-rows, SEC-07 is architecture-scoped in full; no status change.",
        CHECKLIST,
        EQOA_DECISIONS,
    ),
    "EQOA-A3-025": executed(
        "ECS-S3-09",
        "Each PRD row is classified with an architecture vehicle (ENT-AUDIT-X Population E); PRD-06 and PRD-11 cite PROD-Q-P3 as supporting evidence only.",
        CHECKLIST,
        EQOA_DECISIONS,
    ),
    "EQOA-A7-019": executed(
        "ECS-S3-09",
        "The 14 rows are split into an architecture sub-row and a live sub-row owned by PROD-Q; both stay OPEN.",
        CHECKLIST,
        EQOA_DECISIONS,
    ),
    "EQOA-A1-018": blocked(
        "No waiver: DIST-SCALE-X stays BLOCKS.",
        "Independent stage audit of DIST-SCALE-X at the wave audited SHA. Unblocks: the audit record.",
        "DIST-SCALE-X stage owner / independent auditor",
    ),
    "EQOA-A7-025": blocked(
        "Only an extract of the delegation record is committed.",
        "Publish the delegation master record and obtain the Operator re-affirmation in a tracked signature. Unblocks: both are committed.",
        "Operator",
        f"{EQO}/campaign_a/extracts/registers/CERT_DELEGATED_DECISIONS.json",
    ),
}


def read(path):
    return (ROOT / path).read_text(encoding="utf-8").replace("\r\n", "\n")


def jsonl(path):
    return [json.loads(line) for line in read(path).split("\n") if line.strip()]


def spec_routes():
    """Finding -> task from the Appendix A.5 table of the delivery specification."""
    section = read(SPEC).split("### A.5 ", 1)[1].split("\n### ", 1)[0]
    routes = {}
    for line in section.split("\n"):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 4 or not cells[0].startswith("ECS-"):
            continue
        findings = re.findall(r"EQOA-A\d-\d{3}", cells[3])
        if len(findings) != int(cells[2]):
            raise ValueError(f"A.5 count mismatch for {cells[0]}")
        for finding in findings:
            if finding in routes:
                raise ValueError(f"A.5 lists {finding} twice")
            routes[finding] = cells[0]
    return routes


def r13_routes():
    return {f: t for f, t in spec_routes().items() if t in W4_TASKS + S5_TASKS}


# Not dispositions under spec 1.8: an exact blocker or an open decision is listed separately.
NOT_A_DISPOSITION = ("EXACT_BLOCKER", "BLOCKED", "PENDING_DECISION")


def verdicts(path):
    """Finding -> verdict from the verdict table of an independent verification record."""
    found = {}
    for line in read(path).split("\n"):
        if not line.startswith("| EQOA-"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        hit = [c for c in cells[1:] if c in ("CONFIRMED", "CONFIRMED_SCOPED", "REJECTED")]
        if hit:
            found[cells[0]] = hit[0]
    return found


def per_row_cells(path, section_title):
    """Finding -> table cells of the per-row findings table of an independent verdict (`| A2-033 | ACCEPT ... | basis |`)."""
    section = read(path).split(section_title, 1)[1].split("\n## ", 1)[0]
    found = {}
    for line in section.split("\n"):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and re.fullmatch(r"A\d-\d{3}", cells[0]):
            word = cells[1].split(" ", 1)[0]
            if word not in ("ACCEPT", "REJECT"):
                raise ValueError(f"{cells[0]}: unreadable verdict {cells[1]!r} in {path}")
            found[f"EQOA-{cells[0]}"] = cells
    return found


def per_row_cells_v9(path):
    """Finding -> table cells of the per-row verdict table of verdict 9 (`| A1-011 | CONFIRMED | basis |`)."""
    section = read(path).split(V9_SECTION, 1)[1].split("\n## ", 1)[0]
    found = {}
    for line in section.split("\n"):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"A\d-\d{3}", cells[0]):
            if cells[1] not in ("CONFIRMED", "CONFIRMED_SCOPED"):
                raise ValueError(f"{cells[0]}: verdict 9 verdict {cells[1]!r} cannot be ingested")
            found[f"EQOA-{cells[0]}"] = cells
    return found


def per_row_verdicts_v10(path):
    """Finding -> verdict word from the per-row table of verdict 10."""
    section = read(path).split(V10_SECTION, 1)[1].split("\n## ", 1)[0]
    found = {}
    for line in section.split("\n"):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and re.fullmatch(r"EQOA-A\d-\d{3}", cells[0]):
            word = cells[1].split(" ", 1)[0]
            if word not in ("CONFIRMED", "CONFIRMED_SCOPED", "NOT_CONFIRMED"):
                raise ValueError(f"{cells[0]}: verdict 10 verdict {cells[1]!r} cannot be ingested")
            found[cells[0]] = word
    return found


def per_row_verdicts_v11(path):
    """Finding -> verdict word from verdict 11; only the lines that name a row (`row EQOA-...`) are row verdicts."""
    section = read(path).split(V11_SECTION, 1)[1].split("\n## ", 1)[0]
    found = {}
    for line in section.split("\n"):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        named = re.search(r"\brow (EQOA-A\d-\d{3})\b", cells[0])
        if named and len(cells) >= 2:
            if cells[1].split(";", 1)[0] != "CONFIRMED":
                raise ValueError(f"{named[1]}: verdict 11 verdict {cells[1]!r} cannot be ingested")
            found[named[1]] = "CONFIRMED"
    return found


def _mapped(cells_by_finding):
    return {f: "CONFIRMED" if c[1].startswith("ACCEPT") else "REJECTED" for f, c in cells_by_finding.items()}


def verdicts_v7(path):
    """Finding -> verdict from the per-row table of verdict 7; ACCEPT maps to CONFIRMED."""
    return _mapped(per_row_cells(path, V7_SECTION))


def verdicts_v8(path):
    """Finding -> verdict from the per-row table of verdict 8; ACCEPT (with any qualifier) maps to CONFIRMED."""
    return _mapped(per_row_cells(path, V8_SECTION))


def v8_conditions(basis):
    """The numbered conditions of an `ACCEPT with conditions` basis cell (`Conditions: (1) ...; (2) ...`)."""
    if "Conditions:" not in basis:
        raise ValueError(f"no conditions in the basis {basis[:60]!r}")
    parts = re.split(r"\(\d\)\s*", basis.split("Conditions:", 1)[1])
    conditions = [p.strip().rstrip(";").strip() for p in parts if p.strip()]
    if not conditions:
        raise ValueError("an ACCEPT with conditions row lists no condition")
    return conditions


def build_rows():
    accounting = {r["finding_id"]: r for r in jsonl(ACCOUNTING)}
    matrix = {r["original_id"]: r for r in jsonl(MATRIX)}
    owner_docs = {r["finding_id"]: r for r in jsonl(S3_05) if r["disposition"] != "OWNED_ELSEWHERE"}
    decisions = {r["finding_id"]: r for r in jsonl(S3_06)}
    closures = {r["finding_id"]: r for r in jsonl(S3_09_CLOSURES)}
    checks = {r["finding_id"]: r for r in jsonl(S3_09_BLOCKER_CHECK)}
    route_checks = {r["finding_id"]: r for r in jsonl(S3_09_ROUTE_BLOCKER_CHECK)}
    opd = opd_records()
    later = opd_records(OPD_1226_SOURCE, S3_09_OPD_1226)
    frozen = {r["finding_id"]: r for r in jsonl(S3_09_FROZEN_BASE)}
    audited = {}
    for path in (S3_07_AUD, S3_08_AUD, S3_09_AUD):
        audited.update({f: {"verdict": v, "source": path} for f, v in verdicts(path).items()})

    v7 = {f: {"verdict": v, "source": S3_09_V7} for f, v in verdicts_v7(S3_09_V7).items()}
    v7_cells = per_row_cells(S3_09_V7, V7_SECTION)
    v8_cells = per_row_cells(S3_09_V8, V8_SECTION)
    v8 = {f: {"verdict": v, "source": S3_09_V8} for f, v in _mapped(v8_cells).items()}
    v9_cells = per_row_cells_v9(S3_09_V9)
    if tuple(sorted(v9_cells)) != V9_ROWS:
        raise ValueError(f"verdict 9 judges {sorted(v9_cells)}, expected {list(V9_ROWS)}")
    v10 = per_row_verdicts_v10(S3_09_V10)
    v11 = per_row_verdicts_v11(S3_09_V11)
    for number, judged, expected in ((10, v10, V10_ROWS), (11, v11, V11_ROWS)):
        if tuple(sorted(judged)) != expected:
            raise ValueError(f"verdict {number} judges {sorted(judged)}, expected {list(expected)}")
    rows = []
    for finding, task in sorted(r13_routes().items()):
        source = accounting[finding]
        row = {
            "finding_id": finding,
            "w4_route": source["assigned_task_id"],
            "owning_task": task,
            "severity": source["severity"],
            "arch_freeze_impact": matrix[finding]["effective_arch_freeze_impact"],
            "accounting_status": source["status"],
            "disposition": None,
            "disposition_source": None,
            "blocker": None,
            "consequence_execution": None,
            "consequence_route": None,
            "independent_verdict": audited.get(finding),
        }
        if task in S5_TASKS:
            row.update(disposition="LISTED_FOR_OWNING_S5_TASK", disposition_source=SPEC)
        elif finding in owner_docs:
            record = owner_docs[finding]
            row.update(disposition=record["disposition"], disposition_source=S3_05)
            if record["blocker"]:
                row["blocker"] = {
                    "text": record["blocker"]["needed_decision"],
                    "owner": record["blocker"]["deciding_authority"],
                }
        elif finding in decisions:
            record = decisions[finding]
            row.update(
                disposition=record["resulting_disposition"],
                disposition_source=S3_06,
                consequence_execution=record["consequence_execution"],
            )
            if record["exact_blocker"]:
                row["blocker"] = {"text": record["exact_blocker"], "owner": record["deciding_authority"]}
            route = CONSEQUENCE_ROUTES.get(finding)
            if route:
                missing = [p for p in route["evidence"] if not (ROOT / p).exists()]
                if missing:
                    raise ValueError(f"{finding}: route evidence missing {missing}")
                row["consequence_route"] = {k: route[k] for k in ("state", "task", "note", "evidence")}
                row["blocker"] = row["blocker"] or route["blocker"]
        elif finding in MARKDOWN_DISPOSITIONS:
            disposition, path, anchor = MARKDOWN_DISPOSITIONS[finding]
            if anchor not in read(path):
                raise ValueError(f"{finding}: anchor not found in {path}")
            row.update(disposition=disposition, disposition_source=path)
            if finding == "EQOA-A3-030":
                row["blocker"] = {
                    "text": "Full ENT-AUDIT-X/EVOL-X FULL and FREEZE gate with exact-SHA closure pin not run (Operator-mode or CI profile), then independent acceptance.",
                    "owner": "ENT-AUDIT-X owner (ARCH-FREEZE); Operator or CI for the broad profile",
                }
        else:
            row["blocker"] = {
                "text": f"Missing input: no committed {task} record carries a disposition for {finding}.",
                "owner": task,
            }
        correction = closures.get(finding)
        if correction or finding in opd or finding in later:
            if finding not in frozen:
                raise ValueError(f"{finding}: a layered row has no frozen base state in {S3_09_FROZEN_BASE}")
            row.update({k: frozen[finding][k] for k in ("disposition", "disposition_source", "blocker")})
        if correction:
            for key in ("disposition_source", "closure_evidence"):
                for path in correction.get(key) if isinstance(correction.get(key), list) else [correction.get(key)]:
                    if path and not path.startswith("git:") and not (ROOT / path.split("#")[0]).exists():
                        raise ValueError(f"{finding}: closure evidence missing {path}")
            row["superseded"] = {
                "disposition": row["disposition"],
                "disposition_source": row["disposition_source"],
                "blocker": row["blocker"],
                "independent_verdict": row["independent_verdict"],
            }
            row["disposition"] = correction["new_disposition"]
            row["disposition_source"] = correction["disposition_source"]
            row["blocker"] = correction["blocker"]
            row["closure_correction"] = {
                "record": S3_09_CLOSURES,
                "supersedes": {
                    "disposition": row["superseded"]["disposition"],
                    "disposition_source": row["superseded"]["disposition_source"],
                },
                "failed_verdicts": correction.get("failed_verdicts", []),
                "old_state": correction["old_state"],
                "new_state": correction["new_state"],
                "evidence": correction["evidence"],
            }
            # The producer-made change is not verified: the old verdict stays as history only.
            row["independent_verdict"] = None
            row["verification_state"] = "PENDING_REVERIFICATION"
            if finding in v7:
                # Verdict 7 judged this corrected row; a correction without a verdict there stays pending.
                row["independent_verdict"] = v7[finding]
                del row["verification_state"]
        if finding in V7_CONDITION_ROWS:
            # The CONFIRMED of verdict 7 carries a condition in its own basis cell; keep it on the row.
            row["verdict_condition"] = {"source": S3_09_V7, "text": v7_cells[finding][2]}
        if finding in v8:
            apply_v8(row, v8[finding], v8_cells[finding])
        if finding in opd:
            apply_opd(row, opd[finding], checks, route_checks)
        if finding in v9_cells:
            apply_v9(row, v9_cells[finding])
        if finding in later:
            apply_later_opd(row, later[finding], checks, route_checks)
        if finding in v10:
            apply_row_verdict(row, v10[finding], S3_09_V10, 10)
        if finding in v11:
            apply_row_verdict(row, v11[finding], S3_09_V11, 11)
        rows.append(row)
    named = set(opd) | set(later)
    if not named <= {r["finding_id"] for r in rows}:
        raise ValueError(
            f"OPD application names rows outside the accounting: {sorted(named - {r['finding_id'] for r in rows})}"
        )
    blocked_ids = {
        r["finding_id"] for r in rows if r["disposition"] in NOT_A_DISPOSITION and r["owning_task"] in W4_TASKS
    }
    if blocked_ids != set(checks):
        raise ValueError(f"blocker check mismatch: {sorted(blocked_ids ^ set(checks))}")
    routed_ids = {
        r["finding_id"] for r in rows if r["consequence_route"] and r["consequence_route"]["state"] == "EXACT_BLOCKER"
    }
    if routed_ids != set(route_checks):
        raise ValueError(f"route blocker check mismatch: {sorted(routed_ids ^ set(route_checks))}")
    for row in rows:
        check = checks.get(row["finding_id"]) or route_checks.get(row["finding_id"])
        if not check:
            continue
        validate_check(row["finding_id"], check)
        row["blocker_check"] = {k: check[k] for k in CHECK_FIELDS}
        # One accountable owner and one text shape for every blocker; the owner of the text is the owner of the check.
        row["blocker"] = {"text": blocker_text(check), "owner": check["owner"]}
    return rows


def opd_records(source=OPD_SOURCE, path=S3_09_OPD):
    """Finding -> application record of an Operator decision; each must quote the decision row that names the finding."""
    text = read(source)
    found = {}
    for record in jsonl(path):
        finding = record["finding_id"]
        if finding in found:
            raise ValueError(f"{finding}: applied twice")
        decision_row = next((ln for ln in text.split("\n") if ln.startswith(f"| {record['opd_id']} |")), None)
        if decision_row is None or record["decision_quote"] not in decision_row:
            raise ValueError(f"{finding}: the quoted decision is not in {record['opd_id']}")
        if finding.removeprefix("EQOA-") not in decision_row:
            raise ValueError(f"{finding}: {record['opd_id']} does not name this finding")
        if record["effect"] not in OPD_ALLOWED_EFFECTS:
            raise ValueError(f"{finding}: unknown effect {record['effect']!r}")
        if not record.get("not_settled") and record["effect"] != "ACCEPTED_LIMITATION":
            raise ValueError(f"{finding}: a record that settles only part of a row must say what is not settled")
        found[finding] = record
    return found


def apply_opd(row, record, checks, route_checks, *, key="opd_application", source=OPD_SOURCE, record_path=S3_09_OPD):
    """Apply one Operator decision, only as far as its text goes; the earlier state stays visible under `superseded`."""
    finding = row["finding_id"]
    previous_check = checks.get(finding) or route_checks.get(finding)
    application = {
        "opd_id": record["opd_id"],
        "source": source,
        "record": record_path,
        "decision_quote": record["decision_quote"],
        "effect": record["effect"],
        "not_settled": record.get("not_settled", []),
        "superseded": {
            "disposition": row["disposition"],
            "disposition_source": row["disposition_source"],
            "blocker": row["blocker"],
            "blocker_check": previous_check,
            "consequence_route": row["consequence_route"],
        },
    }
    for field in ("closing_criterion", "limitation"):
        if field in record:
            application[field] = record[field]
    if row["independent_verdict"]:
        application["independent_verdict_covers"] = (
            "the row as it was before this application; the changed wording or disposition is not independently verified"
        )
    row[key] = application
    if "new_disposition" in record:
        row["disposition"] = record["new_disposition"]
        row["disposition_source"] = source
        row["blocker"] = None
        checks.pop(finding, None)
    if "consequence_execution" in record:
        row["consequence_execution"] = record["consequence_execution"]
    route = record.get("consequence_route")
    if route:
        missing = [p for p in route["evidence"] if not (ROOT / p).exists()]
        if missing:
            raise ValueError(f"{finding}: route evidence missing {missing}")
        row["consequence_route"] = {k: route[k] for k in ("state", "task", "note", "evidence")}
        row["blocker"] = None
        checks.pop(finding, None)
        if route["state"] == "EXACT_BLOCKER":
            route_checks[finding] = {"finding_id": finding, **record["blocker_check"]}
    elif record.get("blocker_check"):
        if previous_check is None:
            raise ValueError(f"{finding}: no blocker check to narrow")
        checks[finding] = {**previous_check, **record["blocker_check"]}


def apply_later_opd(row, record, checks, route_checks):
    """Apply a decision of 2026-12-26 on top of the earlier layers; no earlier verdict covers the changed row."""
    finding = row["finding_id"]
    previous_check = checks.get(finding) or route_checks.get(finding)
    if previous_check:
        # The text the row carried after the earlier layers is the one built from its blocker check.
        row["blocker"] = {"text": blocker_text(previous_check), "owner": previous_check["owner"]}
    previous = row["independent_verdict"]
    history = list(row.get("superseded_verdicts", []))
    if previous:
        entry = {
            **previous,
            "covers": "the row before the application of 2026-12-26; not covering the current text",
        }
        for field, name in (
            ("verdict_qualifier", "qualifier"),
            ("verdict_condition", "condition"),
            ("blocker_text_edit_after_verdict", "blocker_text_edit"),
        ):
            if field in row:
                entry[name] = row.pop(field)
        history.append(entry)
    if history:
        row["superseded_verdicts"] = history
    apply_opd(row, record, checks, route_checks, key=OPD_1226_KEY, source=OPD_1226_SOURCE, record_path=S3_09_OPD_1226)
    row[OPD_1226_KEY]["independent_verdict_covers"] = (
        "none: the row as changed by this application is not independently verified"
    )
    if "opd_application" in row:
        row["opd_application"]["independent_verdict_covers"] = (
            "the row as it was before the application of 2026-12-26 (superseded_verdicts)"
        )
    row["independent_verdict"] = None
    row["verification_state"] = "PENDING_REVERIFICATION"


def apply_v8(row, verdict, cells):
    """Ingest a verdict 8 row verdict; its qualifier and conditions stay on the row, a blocker never becomes a disposition."""
    finding = row["finding_id"]
    previous = row["independent_verdict"]
    if previous and previous["source"] != verdict["source"]:
        # Judged an earlier text of this row: kept as history only, not presented as covering the current text.
        row["superseded_verdicts"] = [
            {
                **previous,
                "covers": "an earlier text of this row; superseded by verdict 8 and not covering the current text",
            }
        ]
    row["independent_verdict"] = verdict
    row.pop("verification_state", None)
    qualifier = {"source": S3_09_V8, "text": cells[1], "basis": cells[2]}
    if cells[1].startswith("ACCEPT with conditions"):
        qualifier["conditions"] = v8_conditions(cells[2])
        if finding == "EQOA-A7-033":
            qualifier["acceptance_level"] = (
                "program-owner level under the Operator decision OD-EQO-09=A (aggregate: 120 gap owners); "
                "accountable_person is empty by design (DP-47 model); no named person per row is claimed"
            )
    if cells[1].startswith("ACCEPT as exact blocker"):
        if row["disposition"] not in NOT_A_DISPOSITION:
            raise ValueError(f"{finding}: an accepted exact blocker must stay an exact blocker")
        qualifier["counts_as_disposition"] = False
    row["verdict_qualifier"] = qualifier
    if finding in V8_TEXT_EDITS:
        finding_id, reviewed_sha, change = V8_TEXT_EDITS[finding]
        row["blocker_text_edit_after_verdict"] = {
            "implements_finding": finding_id,
            "verdict_8_reviewed_revision": V8_REVIEWED_REVISION,
            "verdict_8_reviewed_blocker_text_sha256": reviewed_sha,
            "change": change,
            "independent_verification": "none for the edited wording; verdict 8 judged the earlier text and named this finding",
        }


def apply_v9(row, cells):
    """Ingest a verdict 9 row verdict: it judged the current text, earlier verdicts stay as history; a scope stays on the row."""
    finding = row["finding_id"]
    previous = row["independent_verdict"]
    history = list(row.get("superseded_verdicts", []))
    old_qualifier = row.pop("verdict_qualifier", None)
    old_condition = row.pop("verdict_condition", None)
    if previous:
        entry = {
            **previous,
            "covers": "an earlier text of this row; superseded by verdict 9 and not covering the current text",
        }
        if old_qualifier:
            entry["qualifier"] = old_qualifier
        if old_condition:
            entry["condition"] = old_condition
        history.append(entry)
    if history:
        row["superseded_verdicts"] = history
    row["independent_verdict"] = {"verdict": cells[1], "source": S3_09_V9}
    row.pop("verification_state", None)
    if cells[1] == "CONFIRMED_SCOPED":
        row["verdict_qualifier"] = {"source": S3_09_V9, "text": cells[1], "scope": V9_SCOPE[finding], "basis": cells[2]}
    elif finding in V9_SCOPE:
        raise ValueError(f"{finding}: a scope is recorded for a verdict that is not scoped")
    if old_qualifier and old_qualifier.get("counts_as_disposition") is False:
        row.setdefault("verdict_qualifier", {"source": S3_09_V9, "text": cells[1], "basis": cells[2]})
        row["verdict_qualifier"]["counts_as_disposition"] = False
    if finding in V8_TEXT_EDITS and "blocker_text_edit_after_verdict" in row:
        row["blocker_text_edit_after_verdict"]["independent_verification"] = (
            "verdict 9 judged the current wording and records the finding as resolved"
        )
    if "opd_application" in row:
        row["opd_application"]["independent_verdict_covers"] = (
            "the current text of the row, as changed by this application (verdict 9)"
        )


def apply_row_verdict(row, word, source, number):
    """Ingest a verdict 10 or 11 row verdict; an earlier one stays as history, disposition and blocker are not touched."""
    finding = row["finding_id"]
    if OPD_1226_KEY not in row:
        raise ValueError(f"{finding}: verdict {number} judged a row changed on 2026-12-26, this one was not")
    previous = row["independent_verdict"]
    if previous:
        row["superseded_verdicts"].append(
            {
                **previous,
                "covers": f"an earlier text of this row; superseded by verdict {number} and not covering the current text",
            }
        )
    row["independent_verdict"] = {"verdict": word, "source": source}
    row.pop("verification_state", None)
    row[OPD_1226_KEY]["independent_verdict_covers"] = f"the row as changed by this application (verdict {number})"
    if number == 11 and finding in V11_TEXT_EDITS:
        finding_id, reviewed_sha, change = V11_TEXT_EDITS[finding]
        row["blocker_text_edit_after_verdict"] = {
            "implements_finding": finding_id,
            "verdict_11_reviewed_revision": V11_REVIEWED_REVISION,
            "verdict_11_reviewed_blocker_text_sha256": reviewed_sha,
            "change": change,
            "independent_verification": "none for the edited wording; verdict 11 judged the earlier text and named this finding",
        }


def validate_check(finding, check):
    """Spec 1.8: a blocker names revision, evidence, required input, route, one owner and the real consumer."""
    missing = [k for k in CHECK_FIELDS if k != "consulted" and check.get(k) in (None, "")]
    if not isinstance(check.get("consulted"), list):
        missing.append("consulted")
    if missing:
        raise ValueError(f"{finding}: blocker check lacks {missing}")
    if not re.fullmatch(r"[0-9a-f]{40}", check["revision_checked"]):
        raise ValueError(f"{finding}: revision must be a full sha")
    if not commit_exists(check["revision_checked"]):
        raise ValueError(f"{finding}: revision is not a commit of this repository")
    if not (ROOT / check["evidence_file"]).is_file():
        raise ValueError(f"{finding}: evidence file missing {check['evidence_file']}")
    if re.search(r"( with | and | or |[,;/+&])", check["owner"]):
        raise ValueError(f"{finding}: more than one accountable owner: {check['owner']!r}")
    if check["consumer"] not in CONSUMERS:
        raise ValueError(f"{finding}: consumer {check['consumer']!r} is not a decision consumer")
    needs_freeze = "freeze sha" in f"{check['label']} {check['required_input']}".lower()
    if needs_freeze and check["consumer"] != FREEZE_CONSUMER:
        raise ValueError(f"{finding}: a freeze-SHA input can only be consumed by {FREEZE_CONSUMER}")


def commit_exists(sha):
    """True for a commit of this repository; a shallow clone cannot decide and accepts a non-zero sha."""

    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)

    if git("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0:
        return True
    return set(sha) != {"0"} and git("rev-parse", "--is-shallow-repository").stdout.strip() == "true"


def blocker_text(check):
    consulted = f" Consulted (not accountable): {', '.join(check['consulted'])}." if check["consulted"] else ""
    return (
        f"[{check['label']}] Revision {check['revision_checked']}. Evidence: {check['evidence_file']}. "
        f"Required input: {check['required_input']}. Unblock route: {check['unblock_route']}. "
        f"Accountable owner: {check['owner']}.{consulted} Consumed by: {check['consumer']}."
    )


def _changed(row):
    """A disposition counts as superseded only when its value changed."""
    return bool(row.get("closure_correction")) and row["disposition"] != row["superseded"]["disposition"]


def summarize(rows):
    def count(values):
        return dict(sorted(collections.Counter(values).items()))

    w4 = [r for r in rows if r["owning_task"] in W4_TASKS]
    earlier = [r for r in rows if r["accounting_status"].startswith("ALREADY_CORRECTED_")]
    corrections = [r for r in rows if r["accounting_status"] == "MISSING_OWNER_AUTHORIZATION"]
    batches = json.loads(read(OBLIGATIONS))["owner_batches"]
    unrouted = [
        r["finding_id"]
        for r in rows
        if r["disposition"] == "SETTLING_OWNER_DECISION"
        and "rows handled by ECS-" not in r["consequence_execution"]
        and not r["consequence_route"]
    ]
    return {
        "findings_total": len(rows),
        "findings_unique": len({r["finding_id"] for r in rows}),
        "w4_routed": len(w4),
        "w4_routed_without_disposition": sorted(r["finding_id"] for r in w4 if r["disposition"] is None),
        "listed_for_s5": len(rows) - len(w4),
        "listed_for_s5_by_task": count(r["owning_task"] for r in rows if r["owning_task"] in S5_TASKS),
        "by_owning_task": count(r["owning_task"] for r in rows),
        "by_disposition": count(str(r["disposition"]) for r in rows),
        "earlier_dispositions": len(earlier),
        "earlier_dispositions_by_current_disposition": count(r["disposition"] for r in earlier),
        "obligation_patches": len({i for b in batches for i in b["obligation_ids"]}),
        "obligation_patch_files_with_later_delta": sum(
            f["state"] != "BYTE_IDENTICAL_TO_DELIVERED_CORRECTION" for b in batches for f in b["files"]
        ),
        "corrections_missing_authorization": len(corrections),
        "corrections_by_current_disposition": count(str(r["disposition"]) for r in corrections),
        "impact": count(r["arch_freeze_impact"] for r in rows),
        "blocks_findings": sorted(r["finding_id"] for r in rows if r["arch_freeze_impact"] == "BLOCKS_ARCH_FREEZE"),
        "w4_with_spec_1_8_disposition": sum(r["disposition"] not in NOT_A_DISPOSITION for r in w4),
        "w4_exact_blockers": sum(r["disposition"] in NOT_A_DISPOSITION for r in w4),
        "earlier_dispositions_unchanged": len([r for r in earlier if not _changed(r)]),
        "earlier_dispositions_untouched": len([r for r in earlier if not r.get("closure_correction")]),
        "w4_acceptance_all_rows_with_disposition": "MET"
        if not [r for r in w4 if r["disposition"] in NOT_A_DISPOSITION]
        else "NOT_MET",
        "earlier_dispositions_literally_unchanged": "MET"
        if len([r for r in earlier if not r.get("closure_correction")]) == len(earlier)
        else "NOT_MET",
        "verdict_8_ingested": sorted(
            r["finding_id"] for r in rows if r["independent_verdict"] and r["independent_verdict"]["source"] == S3_09_V8
        ),
        "verdict_9_ingested": sorted(
            r["finding_id"] for r in rows if r["independent_verdict"] and r["independent_verdict"]["source"] == S3_09_V9
        ),
        "verdict_9_scoped": sorted(
            r["finding_id"]
            for r in rows
            if r["independent_verdict"]
            and r["independent_verdict"] == {"verdict": "CONFIRMED_SCOPED", "source": S3_09_V9}
        ),
        "verdict_10_ingested": sorted(
            r["finding_id"]
            for r in rows
            if r["independent_verdict"] and r["independent_verdict"]["source"] == S3_09_V10
        ),
        "verdict_11_ingested": sorted(
            r["finding_id"]
            for r in rows
            if r["independent_verdict"] and r["independent_verdict"]["source"] == S3_09_V11
        ),
        "verdict_8_confirmed_exact_blockers": sorted(
            r["finding_id"] for r in rows if r.get("verdict_qualifier", {}).get("counts_as_disposition") is False
        ),
        "earlier_dispositions_superseded": sorted(r["finding_id"] for r in earlier if _changed(r)),
        "earlier_dispositions_unchanged_with_evidence_only_correction": sorted(
            r["finding_id"] for r in earlier if r.get("closure_correction") and not _changed(r)
        ),
        "blocker_check_by_input_class": count(
            r["blocker_check"]["input_class"] for r in rows if r.get("blocker_check")
        ),
        "blocker_check_by_consumer": count(r["blocker_check"]["consumer"] for r in rows if r.get("blocker_check")),
        "closure_corrections": len([r for r in rows if r.get("closure_correction")]),
        "closure_corrections_pending_reverification": sorted(
            r["finding_id"]
            for r in rows
            if r.get("closure_correction")
            and r.get("verification_state") == "PENDING_REVERIFICATION"
            and OPD_1226_KEY not in r
        ),
        "closure_corrections_by_disposition": count(r["disposition"] for r in rows if r.get("closure_correction")),
        "s5_listed_for_owning_task": sum(r["disposition"] == "LISTED_FOR_OWNING_S5_TASK" for r in rows),
        "route_blocker_checks": len([r for r in rows if r["consequence_route"] and r.get("blocker_check")]),
        "rows_exact_blocker_listed_separately": sorted(
            r["finding_id"] for r in rows if r["disposition"] in NOT_A_DISPOSITION
        ),
        "blockers_total": sum(r["blocker"] is not None for r in rows),
        "blockers_by_task": count(r["owning_task"] for r in rows if r["blocker"]),
        "independent_verdicts": count(r["independent_verdict"]["verdict"] for r in rows if r["independent_verdict"]),
        "w4_routed_without_independent_verdict": sum(r["independent_verdict"] is None for r in w4),
        "w4_routed_without_independent_verdict_by_task": count(
            r["owning_task"] for r in w4 if r["independent_verdict"] is None
        ),
        "decided_consequences_without_named_ecs_task": unrouted,
        "consequence_routes_by_state": count(r["consequence_route"]["state"] for r in rows if r["consequence_route"]),
        "operator_decisions_applied": {
            r["finding_id"]: f"{r['opd_application']['opd_id']}: {r['opd_application']['effect']}"
            for r in rows
            if r.get("opd_application")
        },
        "operator_decisions_applied_2026_12_26": {
            r["finding_id"]: f"{r[OPD_1226_KEY]['opd_id']}: {r[OPD_1226_KEY]['effect']}"
            for r in rows
            if r.get(OPD_1226_KEY)
        },
        "rows_changed_on_2026_12_26_pending_verification": sorted(
            r["finding_id"]
            for r in rows
            if r.get(OPD_1226_KEY) and r.get("verification_state") == "PENDING_REVERIFICATION"
        ),
    }


def worklist_line(row):
    finding = row["finding_id"]
    if row["owning_task"] in S5_TASKS:
        return (
            finding,
            f"listed for {row['owning_task']}, impact {row['arch_freeze_impact']}",
            f"Appendix A.5 lists it under {row['owning_task']}; the matrix impact is {row['arch_freeze_impact']}",
            f"`{SPEC}`, `{MATRIX}`",
        )
    correction = row.get("closure_correction")
    if OPD_1226_KEY in row:
        application = row[OPD_1226_KEY]
        return (
            finding,
            row["disposition"],
            f"{application['opd_id']} applied ({application['effect']}); the changed row is not independently verified",
            f"`{OPD_1226_SOURCE}`, `{S3_09_OPD_1226}`",
        )
    if correction is None:
        application = row["opd_application"]
        return (
            finding,
            row["disposition"],
            f"{application['opd_id']} applied ({application['effect']}); the changed wording is not independently verified",
            f"`{OPD_SOURCE}`, `{S3_09_OPD}`",
        )
    return (
        finding,
        row["disposition"],
        correction["new_state"],
        "; ".join(correction["evidence"]),
    )


def render(rows, summary):
    def cell(text):
        return " ".join(str(text).split()).replace("|", "/")

    def table(header, body):
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        return lines + ["| " + " | ".join(cell(c) for c in line) + " |" for line in body]

    unclosed = [r["finding_id"] for r in rows if r["disposition"] == "DELIVERED_EARLIER" and r["blocker"]]
    out = [
        "# ECS-S3-09 W4 accounting closure: producer record",
        "",
        f"Specification: `{SPEC}` (item ECS-S3-09; contracts C-DSP, C-AUD).",
        "",
        "Generated by `build_w4_accounting.py`; do not edit. Per-finding rows: `W4_ACCOUNTING.jsonl`; counts: `W4_ACCOUNTING_SUMMARY.json`.",
        "Independent verdicts come from the ECS-S3-07, ECS-S3-08 and ECS-S3-09 verdict records, verdict 7 (the corrected rows), verdict 8 (A7-033, A7-034, A3-001) and verdict 9 (the 16 rows changed since verdict 8); rows without one stay open. This record takes no decision and changes no finding, impact or qualification status.",
        "The item acceptance is NOT met while the open items below remain.",
        "",
        "## Counts (computed)",
        "",
        f"- R13 findings: {summary['findings_total']} rows, {summary['findings_unique']} unique.",
        f"- W4-routed rows (ECS-S3-01..08): {summary['w4_routed']}: {summary['w4_with_spec_1_8_disposition']} carry a spec 1.8 disposition and {summary['w4_exact_blockers']} are exact blockers, listed separately below (an exact blocker is not a disposition); without any entry: {', '.join(summary['w4_routed_without_disposition']) or 'none'}.",
        f"- Listed for their owning S5 task (dispositions verified in ECS-S5-44): {summary['listed_for_s5']}.",
        f"- Earlier dispositions (ALREADY_CORRECTED_*): {summary['earlier_dispositions']}, current disposition {summary['earlier_dispositions_by_current_disposition']}.",
        f"- Obligation patches (EDER obligation rows, not findings): {summary['obligation_patches']}; files carrying a later owner delta as recorded in the source: {summary['obligation_patch_files_with_later_delta']}.",
        f"- MISSING_OWNER_AUTHORIZATION corrections: {summary['corrections_missing_authorization']}: {summary['corrections_by_current_disposition']}.",
        f"- Independent verdicts committed: {summary['independent_verdicts']}.",
        "",
        f"- Closure corrections (`W4_CLOSURE_CORRECTIONS.jsonl`): {summary['closure_corrections']} rows ({summary['closure_corrections_by_disposition']}); independent verdict pending re-verification: {', '.join(summary['closure_corrections_pending_reverification']) or 'none'}.",
        f"- S5-listed rows (outside the 174): {summary['s5_listed_for_owning_task']} are listed for their owning S5 task; a listing is not a spec 1.8 disposition. The {len(summary['blocks_findings'])} BLOCKS rows are among them.",
        f"- Earlier dispositions ({summary['earlier_dispositions']}): {summary['earlier_dispositions_untouched']} untouched, {len(summary['earlier_dispositions_unchanged_with_evidence_only_correction'])} keep the disposition word but gained evidence or a pointer ({', '.join(summary['earlier_dispositions_unchanged_with_evidence_only_correction'])}), {len(summary['earlier_dispositions_superseded'])} superseded by a recorded successor ({', '.join(summary['earlier_dispositions_superseded'])}); the original disposition stays visible under `superseded`. The word 'unchanged' is true of {summary['earlier_dispositions_unchanged']} dispositions by their word only.",
        f"- Verdict 8 ingested for {', '.join(summary['verdict_8_ingested'])}. A confirmed exact blocker ({', '.join(summary['verdict_8_confirmed_exact_blockers'])}) stays an exact blocker and is not counted as a disposition; the conditions of each verdict stay on its row under `verdict_qualifier` or `verdict_condition`.",
        f"- Verdict 9 covers the current text of {len(summary['verdict_9_ingested'])} of the rows changed since verdict 8: {', '.join(summary['verdict_9_ingested'])}. It judged the text of each row as it stood then; rows changed on 2026-12-26 are not in this list and keep it as history. The verdicts it replaces stay under `superseded_verdicts`. CONFIRMED_SCOPED rows ({', '.join(summary['verdict_9_scoped'])}) carry their scope under `verdict_qualifier.scope`. It changes no disposition and no count.",
        f"- Verdicts 10 and 11 are advisory reviews, not a G6 pass. Verdict 10 covers {', '.join(summary['verdict_10_ingested'])}; verdict 11 covers {', '.join(summary['verdict_11_ingested'])} (the verdicts of 10 on these stay under `superseded_verdicts`). A confirmed verdict confirms the recorded state of the row only; no blocker becomes a disposition. The A2-033 route was edited after verdict 11 for its finding N-1, and that wording is not verified (`blocker_text_edit_after_verdict`).",
        "- The ECS-S3-09 acceptance is NOT met: the exact blockers are not dispositions, and a verdict, a relayed confirmation or an ingest is not an Operator decision.",
        "",
        "## Item acceptance, read literally",
        "",
        f"- Clause 'all {summary['w4_routed']} W4 rows carry a spec 1.8 disposition': {summary['w4_acceptance_all_rows_with_disposition']}. {summary['w4_with_spec_1_8_disposition']} rows carry a disposition and {summary['w4_exact_blockers']} are exact blockers; an exact blocker is not a disposition. `CLOSED_WITH_EVIDENCE` (A3-018, A6-008, A7-033) is not a word of the 1.8 definition; for A7-033 it stands for a settling owner decision (OD-EQO-09=A).",
        f"- Clause 'earlier dispositions ({summary['earlier_dispositions']}) unchanged': {summary['earlier_dispositions_literally_unchanged']}. Untouched {summary['earlier_dispositions_untouched']}; disposition word kept with added evidence {len(summary['earlier_dispositions_unchanged_with_evidence_only_correction'])}; superseded {len(summary['earlier_dispositions_superseded'])}.",
        "- The literal acceptance clause is NOT MET; the exact blockers stay open until their recorded input exists.",
        "",
        "## By disposition",
        "",
        *table(("Disposition", "Findings"), summary["by_disposition"].items()),
        "",
        *(
            [
                f"The DELIVERED_EARLIER count includes {len(unclosed)} rows that still carry an exact blocker, so they are not closed under spec 1.8: {', '.join(unclosed)}.",
                "",
            ]
            if unclosed
            else []
        ),
        "## Operator decisions applied (2026-12-14)",
        "",
        f"`{OPD_SOURCE}` is the only authority; each row below is changed only as far as the quoted decision text goes (`{S3_09_OPD}`). The earlier state stays on the row under `opd_application.superseded`; the changed wording is not independently verified. An owner assignment or an accepted limitation without a named owner and reopening condition is not a disposition.",
        "",
        *table(
            ("Finding", "Decision", "Effect", "Disposition now", "Not settled by the decision text"),
            [
                (
                    r["finding_id"],
                    r["opd_application"]["opd_id"],
                    r["opd_application"]["effect"],
                    r["disposition"],
                    " ".join(r["opd_application"]["not_settled"]) or "-",
                )
                for r in rows
                if r.get("opd_application")
            ],
        ),
        "",
        "## Operator decisions applied (2026-12-26)",
        "",
        f"A second, later layer on top of the one above: `{OPD_1226_SOURCE}` is its authority (`{S3_09_OPD_1226}`), with the same quote check. The state after the earlier layers stays on the row under `{OPD_1226_KEY}.superseded`, and the earlier verdicts stay under `superseded_verdicts` as history. The independent verdict on each changed row is the one recorded on it (verdicts 10 and 11). A decision settles only what its text says.",
        "",
        *table(
            (
                "Finding",
                "Decision",
                "Effect",
                "Disposition now",
                "Limitation owner and reopening condition",
                "Not settled",
            ),
            [
                (
                    r["finding_id"],
                    r[OPD_1226_KEY]["opd_id"],
                    r[OPD_1226_KEY]["effect"],
                    r["disposition"],
                    f"{limitation['owner']}: {limitation['reopening_condition']}"
                    if (limitation := r[OPD_1226_KEY].get("limitation"))
                    else "-",
                    " ".join(r[OPD_1226_KEY]["not_settled"]) or "-",
                )
                for r in rows
                if r.get(OPD_1226_KEY)
            ],
        ),
        "",
        "## BLOCKS impacts (none removed)",
        "",
        f"Impact per finding is copied from the master finding matrix. BLOCKS_ARCH_FREEZE in this scope: {len(summary['blocks_findings'])}; the same set carries BLOCKS in the Campaign A findings (tested).",
        "",
        *table(
            ("Finding", "Owning task"),
            [(r["finding_id"], r["owning_task"]) for r in rows if r["finding_id"] in summary["blocks_findings"]],
        ),
        "",
        "## Findings owned by S5 tasks",
        "",
        *table(
            ("Finding", "W4 route", "Owning task", "Impact"),
            [
                (r["finding_id"], r["w4_route"], r["owning_task"], r["arch_freeze_impact"])
                for r in rows
                if r["owning_task"] in S5_TASKS
            ],
        ),
        "",
        "## Open items against the item acceptance",
        "",
        f"1. Missing disposition: {', '.join(summary['w4_routed_without_disposition']) or 'none'}.",
        f"2. Independent verification: {summary['w4_routed_without_independent_verdict']} W4-routed dispositions have no committed independent verdict ({summary['w4_routed_without_independent_verdict_by_task']}).",
        f"3. Consequence routing: recorded owner decisions without an ECS task: {', '.join(summary['decided_consequences_without_named_ecs_task']) or 'none'}. Routes by state: {summary['consequence_routes_by_state']} (table below).",
        f"4. Exact blockers: {summary['blockers_total']} (below).",
        "",
        "## Verification worklist (rows without an independent verdict)",
        "",
        "For a verifier; the producer records no verdict. A changed row is checked against its evidence and the verdict that rejected the previous version; an S5 row is checked against Appendix A.5 of the specification (owning task) and the master finding matrix (impact).",
        "",
        *table(
            ("Finding", "Current state", "What to check", "Evidence"),
            [worklist_line(r) for r in rows if r["independent_verdict"] is None],
        ),
        "",
        "Consequence executions recorded by ECS-S3-09 itself (the disposition verdict does not cover them): "
        + ", ".join(
            r["finding_id"]
            for r in rows
            if (c := r["consequence_route"]) and c["state"] == "EXECUTED" and c["task"] == "ECS-S3-09"
        )
        + ". Check each against its row under Consequence routing.",
        "",
        "## Consequence routing",
        "",
        "Producer record, not independently verified. EXECUTED rows keep their disposition; EXACT_BLOCKER rows also appear under Exact blockers.",
        "",
        *table(
            ("Finding", "State", "Task", "Consequence", "Evidence"),
            [
                (r["finding_id"], c["state"], c["task"], c["note"], ", ".join(f"`{p}`" for p in c["evidence"]) or "-")
                for r in rows
                if (c := r["consequence_route"])
            ],
        ),
        "",
        "## Blocker check",
        "",
        "Every blocker row (the exact blockers of the 174 in `W4_BLOCKER_CHECK.jsonl`, and the rows with a consequence routed to ECS-S7-07 in `W4_ROUTE_BLOCKER_CHECK.jsonl`) names its revision, one existing evidence file, the required input, one accountable owner, the unblock route and the item that consumes the decision. The builder fails if any of these is missing, if the owner is compound or the consumer is not a decision consumer.",
        "",
        *table(
            (
                "Finding",
                "Label",
                "Required input",
                "Owner",
                "Consulted",
                "Unblock route",
                "Consumer",
                "Evidence",
                "Doable work?",
            ),
            [
                (
                    r["finding_id"],
                    r["blocker_check"]["label"],
                    r["blocker_check"]["required_input"],
                    r["blocker_check"]["owner"],
                    ", ".join(r["blocker_check"]["consulted"]) or "-",
                    r["blocker_check"]["unblock_route"],
                    r["blocker_check"]["consumer"],
                    r["blocker_check"]["evidence_file"],
                    r["blocker_check"]["doable_work_check"],
                )
                for r in rows
                if r.get("blocker_check")
            ],
        ),
        "",
        "## Exact blockers",
        "",
        *table(
            ("Finding", "Task", "Owner", "Blocker"),
            [
                (r["finding_id"], r["owning_task"], r["blocker"]["owner"], r["blocker"]["text"])
                for r in rows
                if r["blocker"]
            ],
        ),
        "",
    ]
    return "\n".join(out)


def main():
    here = Path(__file__).resolve().parent
    rows = build_rows()
    with open(here / "W4_ACCOUNTING.jsonl", "w", encoding="utf-8", newline="\r\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    (here / "W4_ACCOUNTING_SUMMARY.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (here / "W4_ACCOUNTING_RECORD.md").write_text(render(rows, summary), encoding="utf-8", newline="\r\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
