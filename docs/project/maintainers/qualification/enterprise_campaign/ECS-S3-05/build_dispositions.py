# ruff: noqa: E501, E741
"""Build ECS-S3-05 per-finding dispositions (read-only on the W4 accounting and Package D evidence).

Run from the repository root: python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-05/build_dispositions.py
Writes ECS_S3_05_DISPOSITIONS.jsonl next to this script. Classification rules:
  - SPLIT rows (ECS-S3-01..04) -> OWNED_ELSEWHERE
  - OVERRIDES_BLOCKED -> BLOCKED (exact blocker, deciding authority)
  - CORRECTED_NOW -> corrected in this change
  - everything else -> DELIVERED_EARLIER (evidence: owner canonical document + last revision on development)
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
EQO = ROOT / "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure"
ACC = EQO / "runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl"
PKD = EQO / "runs/ec_acceleration_04_delta_02/PACKAGE_D_W4_OWNER_DELIVERY_EVIDENCE.jsonl"
OUT = Path(__file__).resolve().parent / "ECS_S3_05_DISPOSITIONS.jsonl"

SPLIT = {"EQOA-A3-018": "ECS-S3-01", "EQOA-A4-018": "ECS-S3-02", "EQOA-A6-005": "ECS-S3-03", "EQOA-A6-008": "ECS-S3-04"}

CORRECTED_NOW = {
    "EQOA-A1-020": (
        ["docs/project/maintainers/qualification/platform_domain_completeness/PDC_INDEX.md"],
        "PDC_INDEX header 'Roadmap status' restated from the roadmap row (CLOSED - INDEPENDENTLY AUDITED, OD-PDC-X-CLOSE); roadmap row text and ledger already carried the closed state.",
    ),
}

# Delivered earlier, verified on current development by reading the owner document (not only by the earlier record).
VERIFIED_PATHS = {
    "EQOA-A2-026": [
        "docs/project/maintainers/qualification/CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md",
        "docs/project/maintainers/qualification/iiac_evidence/QUAL-X/audit/AUD-QUALX/AUDIT_REPORT.md",
        "docs/project/maintainers/qualification/iiac_evidence/SKILL-X/audit/AUD-SKILLX/AUDIT_REPORT.md",
        "docs/project/maintainers/qualification/iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE/AUDIT_REPORT.md",
    ],
    "EQOA-A2-032": ["docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md"],
    "EQOA-A7-002": [
        "docs/project/maintainers/qualification/ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md",
        "docs/project/maintainers/qualification/DIAGNOSTIC_GAP_LEDGER.md",
        "docs/project/architecture/DIAGNOSTICS.md",
    ],
    "EQOA-A8-019": ["scripts/docs/check_docs_domain_pairs.py"],
    "EQOA-A3-003": ["docs/project/maintainers/qualification/platform_domain_completeness/PDC_INDEX.md"],
    "EQOA-A4-038": [
        "docs/project/capabilities/architecture/EVOL_X_CHANGE_SAFETY.md",
        "docs/project/maintainers/qualification/ent_audit_x/ENT_AUDIT_X_ARCHITECTURE.md",
        "docs/project/maintainers/qualification/platform_domain_completeness/PDC_OWNERSHIP_MATRIX.md",
    ],
    "EQOA-A4-041": ["agents/README.md"],
    "EQOA-A5-014": [
        "docs/project/maintainers/qualification/pre_ent_enterprise_certification/PRE_ENT_ENTERPRISE_CERTIFICATION_FINAL_MATRIX.md"
    ],
    "EQOA-A7-006": [
        "docs/project/maintainers/qualification/EBH_6_CONDITIONAL_REMEDIATION_REGISTER.md",
        "docs/project/maintainers/qualification/EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md",
        "docs/project/maintainers/qualification/EBH_6_EVIDENCE_FRESHNESS_LEDGER.md",
    ],
    "EQOA-A7-024": [
        "docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_STAGE_SHA_AND_EVIDENCE_REGISTRY.md"
    ],
    "EQOA-A8-001": [
        "docs/project/architecture/CRITIC_VERIFICATION.md",
        "docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md",
    ],
    "EQOA-A8-009": ["docs/project/architecture/AUTONOMOUS_WORK.md"],
}

M = "docs/project/maintainers/"
MQ = M + "qualification/"
ROADMAP = M + "plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"
CHECKLIST = MQ + "PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"

# Corrections of rows the independent verification (V-AUD) rejected: the persisting condition was removed in the owner document.
VAUD_CORRECTED = {
    "EQOA-A1-002": (
        [ROADMAP],
        "one PROD-Q parent status expression per DP-41: OPEN for the live-integration slice; the 2026-11-02 scoped closure is kept as dated history",
    ),
    "EQOA-A1-004": (
        [ROADMAP],
        "history and evidence markers carry no [x]; status cell grammar stated; DUP-X self-dependency removed; malformed rows repaired; NEXT/CURRENT wording on closed rows marked historical",
    ),
    "EQOA-A1-005": ([ROADMAP], "ECAP expanded next to the identifier taxonomy"),
    "EQOA-A1-013": ([ROADMAP], "superseded PROD-Q ledger entries marked historical"),
    "EQOA-A1-023": (
        [
            MQ + "AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md",
            M + "architecture/AW_7C_SCOPED_ADAPTIVE_INTEGRATION_EXECUTION.md",
        ],
        "stale CURRENT / READY FOR AUDIT lines marked superseded by the AW-7C roadmap row",
    ),
    "EQOA-A2-011": (
        [ROADMAP],
        "ledger pins at documentation-only commits labelled DOCS TREE PIN; rejection entry labelled",
    ),
    "EQOA-A2-014": ([ROADMAP], "wave-1 ledger status states the recorded scoped independent acceptance"),
    "EQOA-A2-018": ([ROADMAP], "SCENARIO-FACTORY-X implementation status states the pre-freeze documentation closeout"),
    "EQOA-A2-039": ([ROADMAP], "activation pin and MCP residual and process-deviation lists corrected"),
    "EQOA-A3-006": ([CHECKLIST], "traceability annex gives SHA and record for PASS rows without one; no row changed"),
    "EQOA-A3-029": ([CHECKLIST], "traceability annex gives SHA and record for PASS rows without one; no row changed"),
    "EQOA-A8-018": (
        ["docs/project/capabilities/plan/SCENARIO_FACTORY.md"],
        "plan hub reflects the published pre-freeze phases and Proposed ADR-SFX-001..006",
    ),
}

# V-AUD rejects among the 34 earlier DELIVERED_EARLIER rows: disposition kept (spec ECS-S3-09), remedy added here.
# (paths, note, residual blocker or None)
OPERATOR = "Operator"
VAUD_REMEDIATED = {
    "EQOA-A2-007": (
        [
            MQ + "GOV_X1_GOVERNANCE_AUTHORITY_BOUNDARY_RECERTIFICATION.md",
            MQ + "AW_7C_A2_SCOPED_ADAPTIVE_INTEGRATION_QUALIFICATION.md",
            MQ + "EBH_4_COMMUNICATION_COMPOSITION_BYPASS_CERTIFICATION.md",
            M + "architecture/INT_CONFIG_REAL_X_EXISTING_CAPABILITY_CONFIGURATION_REALIZATION.md",
            M + "architecture/S24_GAP_04_EXTERNAL_CONTRACT_SEMANTIC_COMPATIBILITY.md",
        ],
        "five records marked superseded by their roadmap status row",
        None,
    ),
    "EQOA-A2-033": (
        [],
        "NOT delivered and NOT closed: the EBH-5/6/7 register rows still take no disposition (registers are "
        "Operator-tier). The DELIVERED_EARLIER class is the earlier record, kept only because ECS-S3-09 requires "
        "the 34 earlier dispositions unchanged; the blocker is the current state",
        (
            "Disposition of the open, recommended and tracked rows of the EBH-5, EBH-6 and EBH-7 decision registers (OD-EBH5-03/05/06, OD-EBH6-ADR-*, OD-EBH7-SCOPE-RESIDUAL).",
            OPERATOR,
        ),
    ),
    "EQOA-A2-036": (
        [ROADMAP, MQ + "ent_audit_x/ENT_AUDIT_X_SHA_LADDER.md", MQ + "ent_audit_x/ENT_AUDIT_X_IIAC_CLOSURE_MATRIX.md"],
        "current TES/W3/W4 pins stated, B6 labelled historical, delegation record pinned by commit",
        ("Re-affirmation covering the W5 signing session ent-sign-w5-od-08-2026-11-11 (DP-07).", OPERATOR),
    ),
    "EQOA-A2-044": (
        [
            ROADMAP,
            MQ + "ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md",
            MQ + "ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W5_PARENT_RECERTIFICATION.md",
            MQ + "ENTERPRISE_RUNTIME_INTELLIGENCE_W6_PARENT_RECERTIFICATION.md",
        ],
        "W4/W5/W6 records state that run logs or results are not retained and counts are not independently verifiable",
        (
            "Accept the W4/W5/W6 results as unevidenced, or order a replay with retained logs (C1).",
            "Operator / HARNESS owner",
        ),
    ),
    "EQOA-A2-046": (
        [
            MQ + "HARNESS_W7_HOST_01_CURRENT_HEAD_RECERTIFICATION.md",
            MQ + "HARNESS_W8_BG_01_CURRENT_HEAD_RECERTIFICATION.md",
            MQ + "HARNESS_RESIDUAL_SCHED_01_CURRENT_HEAD_RECERTIFICATION.md",
            MQ + "HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md",
        ],
        "GR6 strict-host and npsc42 nodes pass at 3b074fe19 (run record ECS_S3_05_RESIDUAL_NODES_RUN.md); the seven unrecorded W7 failures are stated as unclassified",
        (
            "Artefact or audit for HARNESS-W7/W8 and SCHED-01 (DP-09); the seven W7 run #4 failures have no recorded node IDs.",
            "HARNESS owner / Operator",
        ),
    ),
    "EQOA-A3-017": (
        [MQ + "HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md"],
        "CE-02 assignment (ADR-PDC-02, DP-38) and FRZ-HRN SHAs and test selections recorded; row U stated as open residual",
        (
            "Row U transport parity for pause and resume: cancel parity is tested, no HTTP or MCP pause entry point exists and resume is HTTP only. Unblocks: a transport pause entry point, or a classification of both as outside transport parity.",
            "PDC-X (FRZ-HRN-08)",
        ),
    ),
    "EQOA-A7-016": (
        [
            "scripts/qualification/pdc_x_requirements.py",
            MQ + "platform_domain_completeness/PDC_GAP_REGISTER.md",
            MQ + "platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md",
        ],
        "shared obligations D6-R014 and D8-R019 marked superseded in the matrix and gap register and counted once; D6-R022 stays D6-owned",
        None,
    ),
    "EQOA-A7-022": (
        [MQ + "mcp_server_x/MCP_SERVER_X_GAP_REGISTER.md"],
        "closing task, SHA and state recorded for all 18 requirements",
        None,
    ),
    "EQOA-A8-007": (
        ["docs/project/architecture/PLATFORM_FOUNDATION.md"],
        "Platform Foundation failure, recovery and lifecycle pointer added",
        None,
    ),
}
CORRECTED_NOW.update(VAUD_CORRECTED)
OWNER_PROGRAM = "owner program"
# Operator decisions of 2026-12-26 applied on still-BLOCKED rows: closed only after an independent check.
APPLIED = {
    "EQOA-A2-015": (
        [MQ.replace("qualification/", "plans/") + "PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md"],
        "OPD-119: the retrospective audit is named as a later audit accepted by the Operator on 2026-12-26.",
    ),
    "EQOA-A2-029": (
        [
            MQ + "EBH_6_E01_PRE_01_INDEPENDENT_ACCEPTANCE_RECORD.md",
            MQ + "EBH_6_E02_AUD_01_INDEPENDENT_ACCEPTANCE_RECORD.md",
            MQ + "EBH_6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md",
        ],
        "OPD-120: the three records carry the dated qualifier 'accepted by the Operator, not independent'; earlier wording kept as history.",
    ),
    "EQOA-A3-001": (
        [MQ + "PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md"],
        "OPD-123: 'Status qualifier' column added; FRZ-FRZ-11 and FRZ-AUD-10 Status is PASS with the qualifier next to it; statuses unchanged.",
    ),
}
BLOCKED = {
    "EQOA-A2-015": (
        "applied, awaiting independent check (OPD-119). The wave-1 G6 report publication named by the finding's acceptance was not part of this order and is not checked here.",
        "independent reviewer; ARCH-FREEZE owner program for the G6 report",
    ),
    "EQOA-A2-029": (
        "applied, awaiting independent check (OPD-120). Documents that cite the three records or EBH-6 as independent, roadmap section 3 among them, are not edited; no auditor identity is recorded.",
        "independent reviewer; Operator for the citing documents",
    ),
    "EQOA-A3-001": (
        "applied in part, awaiting independent check (OPD-123): FRZ-FRZ-11 and FRZ-AUD-10 only. FRZ-EVOL-01/06/07/08/09/10 keep the qualifier in the Status cell, because evol_x_closure_publication_preflight.py (B-06, B-11) requires six cells equal to the certified rendering.",
        "Operator (order the preflight change, then move the six qualifiers); independent reviewer",
    ),
    "EQOA-A3-002": (
        "The ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX must be regenerated at the freeze SHA (ARCH-FREEZE closure runbook); regeneration before that SHA would be a fabricated current status.",
        "ARCH-FREEZE owner program (closure at the freeze SHA)",
    ),
    "EQOA-A4-005": (
        "Dependency fix landed (d7f35e9b5, CORE_ALLOWLIST) but the acceptance requires a regression run of tests/unit/test_dependency_governance.py in the EC pytest slot and an independent audit at an exact SHA; both are outside this docs-only item.",
        "Dependency governance owner (DEP4) / EC verification slot",
    ),
    "EQOA-A5-005": (
        "Ledger rows ADR3-IMP-03-R1 and IMP-03/M4 must cite the later certification SHAs (b466e0a, b672811) together with the ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX row sync; overlaps the AF-CLOSE K4 write set and the SHA binding is an audit-record decision.",
        "ARCH-FREEZE owner program (AF-CLOSE K4)",
    ),
    "EQOA-A5-008": (
        "Boundary-gate extension (scripts/check_no_upward_application_imports.py to all of intergrax/) is a scripts change plus the independent audit noted in T-IGX-033-A; the import itself is already removed.",
        "Owner program (scripts ticket) / Operator scope decision",
    ),
    "EQOA-A7-020": (
        "The two TRACE-X lineage rows remain READY FOR AUDIT with publication pending (SIGN-6, unpublished); superseding them or excluding them from the OPEN count is the roadmap owner's decision after signed publication.",
        "TRACE-X / roadmap owner (Operator signature SIGN-6)",
    ),
    "EQOA-A7-033": (
        "Register rows without owner require an owner assignment, an Operator-owned register decision.",
        "Operator (register owners)",
    ),
    "EQOA-A7-034": (
        "Register rows without severity and reopen conditions need owner-supplied values at the next register refresh; inventing values is not a factual correction.",
        "Operator (register owners)",
    ),
    "EQOA-A7-035": (
        "Snapshot registers are regenerated or retired at the freeze SHA, which has not been reached.",
        "Operator (register owners) / ARCH-FREEZE owner program",
    ),
}


def run(*args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


_rev = {}


def rev(path):
    if path not in _rev:
        _rev[path] = run("git", "log", "-1", "--format=%h", "--", path) if (ROOT / path).exists() else None
    return _rev[path]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    acc = [x for x in load(ACC) if x["assigned_task_id"] == "EQO-W4-02"]
    pkd = {x["finding_id"]: x for x in load(PKD)}
    head = run("git", "rev-parse", "--short", "HEAD")
    # Rows already recorded keep their base_head and evidence revisions; only APPLIED rows are restated.
    prior = {r["finding_id"]: r for r in load(OUT)} if OUT.exists() else {}
    rows = []
    for a in sorted(acc, key=lambda x: x["finding_id"]):
        fid = a["finding_id"]
        p = pkd.get(fid, {})
        row = {
            "finding_id": fid,
            "owner": a["owner"],
            "severity": a["severity"],
            "title": a["title"],
            "accounting_status": a["status"],
            "package_d_disposition": p.get("disposition"),
            "acceptance_preserved": a["acceptance_preserved"],
            "base_head": prior.get(fid, {}).get("base_head", head),
        }
        if fid in SPLIT:
            row.update(
                disposition="OWNED_ELSEWHERE",
                owned_by=SPLIT[fid],
                evidence=[],
                blocker=None,
                note="Split row; disposed by " + SPLIT[fid] + " (spec A.5).",
            )
        elif fid in CORRECTED_NOW:
            paths, note = CORRECTED_NOW[fid]
            row.update(
                disposition="CORRECTED_NOW",
                owned_by="ECS-S3-05",
                blocker=None,
                note=note,
                evidence=[{"path": q, "revision": "this change"} for q in paths],
            )
        elif fid in BLOCKED:
            need, auth = BLOCKED[fid]
            row.update(
                disposition="BLOCKED",
                owned_by="ECS-S3-05",
                evidence=[],
                note="",
                blocker={"needed_decision": need, "deciding_authority": auth},
            )
            if fid in APPLIED:
                paths, note = APPLIED[fid]
                row["note"] = note
                row["evidence"] = [{"path": q, "revision": "this change"} for q in paths]
        else:
            if fid in VERIFIED_PATHS:
                paths, how = VERIFIED_PATHS[fid], "verified on current development in the owner document"
            else:
                paths = []
                if p.get("actual_changed_file"):
                    paths.append(p["actual_changed_file"].replace("\\", "/"))
                cs = p.get("canonical_supporting_source")
                if isinstance(cs, list):
                    paths += cs
                paths += [
                    q
                    for q in a["source_evidence_paths"]
                    if q.startswith("docs/") or q.startswith("agents/") or q.startswith("intergrax/")
                ]
                how = "earlier record " + (
                    "Package D (" + p["disposition"] + ")" if p else "W4 accounting (" + a["status"] + ")"
                )
            seen, ev = set(), []
            for q in paths:
                if q in seen or not isinstance(q, str) or not (ROOT / q).exists():
                    continue
                seen.add(q)
                ev.append({"path": q, "revision": rev(q)})
            commits = []
            for r in a.get("evidence_refs") or []:
                commits += r.get("evidence_commits") or []
            row.update(
                disposition="DELIVERED_EARLIER",
                owned_by="ECS-S3-05",
                blocker=None,
                evidence=ev,
                note=how + ((" ; commits " + ",".join(commits)) if commits else ""),
            )
            if fid in VAUD_REMEDIATED:
                paths, note, residual = VAUD_REMEDIATED[fid]
                row["evidence"] = [e for e in ev if e["path"] not in paths] + [
                    {"path": q, "revision": "this change"} for q in paths
                ]
                row["note"] += " ; after V-AUD: " + note
                if residual:
                    row["blocker"] = {"needed_decision": residual[0], "deciding_authority": residual[1]}
        if fid in prior and fid not in APPLIED:
            row["evidence"] = prior[fid]["evidence"]
        rows.append(row)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "rows to", OUT)


if __name__ == "__main__":
    main()
