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
    "EQOA-A2-014": ["docs/project/maintainers/qualification/ARCH_FREEZE_INDEPENDENT_AUDIT_AND_CLOSURE_MATRIX.md"],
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
    "EQOA-A8-018": [
        "docs/project/capabilities/architecture/EVOL_X_CHANGE_SAFETY.md",
        "docs/project/capabilities/architecture/MCP_SERVER.md",
        "docs/project/capabilities/plan/MCP_SERVER.md",
        "docs/project/maintainers/qualification/platform_domain_completeness/PDC_OWNERSHIP_MATRIX.md",
    ],
}

OWNER_PROGRAM = "owner program"
BLOCKED = {
    "EQOA-A2-015": (
        "Independent audit record for ENTERPRISE-FREEZE-CONTROL-01 is not in the repository; relabelling the roadmap row as operator-accepted or citing an audit record is an acceptance-status decision.",
        "ARCH-FREEZE owner program / Operator (reserved: qualification status)",
    ),
    "EQOA-A2-026": (
        "AUD-QUALX, AUD-SKILLX, AUD-TOOLLIFE dossiers and the master delegation record exist only as gitignored session files; publishing them needs Operator artifact release or an OD (no fabrication).",
        "Operator (artifact release) / QUAL-X, SKILL-X, TOOL-LIFE-X owner programs",
    ),
    "EQOA-A2-029": (
        "Auditor identity/session and independence basis for E01-PRE-01, E02-AUD-01 and B6 can only be recorded by the Operator or by a re-acceptance via an IIAC or delegated session.",
        "Operator / EBH-6 owner program",
    ),
    "EQOA-A2-032": (
        "Marking ARCH_FREEZE_OPERATOR_DECISION_REGISTER ODs superseded by IIAC/PDC-X closures (or opening the missing ODs) changes decision statuses; each row needs the register owner's ruling.",
        "ARCH-FREEZE owner program (Operator, decision register)",
    ),
    "EQOA-A3-001": (
        "Status column still holds historical 'PASS - SCOPED' on FRZ-EVOL-01/06/08/09/10 and others; moving the qualifier to a separate column changes qualification statuses of the freeze checklist (the allowed-status dictionary extension was withdrawn).",
        "D-2 / FRZ checklist owner (Operator)",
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
    "EQOA-A7-002": (
        "Closed-world gap register, diagnostic ledger and debt register rows (for example FIND-FORMAL-B6, FIND-ACCEPTED-BASELINE) need status re-verification by the domain owners; domain docs decide the status.",
        "ARCH-FREEZE and Observability owner programs",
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
    "EQOA-A8-019": (
        "Extending scripts/docs/check_docs_domain_pairs.py to all capability architecture files is a scripts change (README index half already complete via e1d67757f) or an Operator decision accepting the README exemption table.",
        "Owner program (scripts ticket) / Operator",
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
            "base_head": head,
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
        rows.append(row)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "rows to", OUT)


if __name__ == "__main__":
    main()
