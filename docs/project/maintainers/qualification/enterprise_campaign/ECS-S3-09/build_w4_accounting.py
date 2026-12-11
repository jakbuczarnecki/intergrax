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


def build_rows():
    accounting = {r["finding_id"]: r for r in jsonl(ACCOUNTING)}
    matrix = {r["original_id"]: r for r in jsonl(MATRIX)}
    owner_docs = {r["finding_id"]: r for r in jsonl(S3_05) if r["disposition"] != "OWNED_ELSEWHERE"}
    decisions = {r["finding_id"]: r for r in jsonl(S3_06)}
    audited = {}
    for path in (S3_07_AUD, S3_08_AUD):
        audited.update({f: {"verdict": v, "source": path} for f, v in verdicts(path).items()})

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
        rows.append(row)
    return rows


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
        if r["disposition"] == "SETTLING_OWNER_DECISION" and "rows handled by ECS-" not in r["consequence_execution"]
    ]
    return {
        "findings_total": len(rows),
        "findings_unique": len({r["finding_id"] for r in rows}),
        "w4_routed": len(w4),
        "w4_routed_with_disposition": sum(r["disposition"] is not None for r in w4),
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
        "blockers_total": sum(r["blocker"] is not None for r in rows),
        "blockers_by_task": count(r["owning_task"] for r in rows if r["blocker"]),
        "independent_verdicts": count(r["independent_verdict"]["verdict"] for r in rows if r["independent_verdict"]),
        "w4_routed_without_independent_verdict": sum(r["independent_verdict"] is None for r in w4),
        "w4_routed_without_independent_verdict_by_task": count(
            r["owning_task"] for r in w4 if r["independent_verdict"] is None
        ),
        "decided_consequences_without_named_ecs_task": unrouted,
    }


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
        "This is the producer part only. It claims no independent verification (V-AUD), takes no decision and changes no finding, impact or qualification status.",
        "The item acceptance is NOT met while the open items below remain.",
        "",
        "## Counts (computed)",
        "",
        f"- R13 findings: {summary['findings_total']} rows, {summary['findings_unique']} unique.",
        f"- W4-routed (ECS-S3-01..08): {summary['w4_routed']}, with a committed disposition: {summary['w4_routed_with_disposition']}; without: {', '.join(summary['w4_routed_without_disposition']) or 'none'}.",
        f"- Listed for their owning S5 task (dispositions verified in ECS-S5-44): {summary['listed_for_s5']}.",
        f"- Earlier dispositions (ALREADY_CORRECTED_*): {summary['earlier_dispositions']}, current disposition {summary['earlier_dispositions_by_current_disposition']}.",
        f"- Obligation patches (EDER obligation rows, not findings): {summary['obligation_patches']}; files carrying a later owner delta as recorded in the source: {summary['obligation_patch_files_with_later_delta']}.",
        f"- MISSING_OWNER_AUTHORIZATION corrections: {summary['corrections_missing_authorization']}: {summary['corrections_by_current_disposition']}.",
        f"- Independent verdicts committed: {summary['independent_verdicts']}.",
        "",
        "## By disposition",
        "",
        *table(("Disposition", "Findings"), summary["by_disposition"].items()),
        "",
        f"The DELIVERED_EARLIER count includes {len(unclosed)} rows that still carry an exact blocker, so they are not closed under spec 1.8: {', '.join(unclosed)}.",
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
        f"3. Consequence routing: {len(summary['decided_consequences_without_named_ecs_task'])} recorded owner decisions name no ECS task for execution: {', '.join(summary['decided_consequences_without_named_ecs_task'])}. This record routes nothing; the task cut belongs to the orchestrator.",
        f"4. Exact blockers: {summary['blockers_total']} (below).",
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
    with open(here / "W4_ACCOUNTING.jsonl", "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = summarize(rows)
    (here / "W4_ACCOUNTING_SUMMARY.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (here / "W4_ACCOUNTING_RECORD.md").write_text(render(rows, summary), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
