# ruff: noqa: E501
"""ECS-S5-44: build the completeness and disposition matrix (producer only)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
QUAL = ROOT / "docs/project/maintainers/qualification"
EQO = QUAL / "enterprise_quality_oversight/eqo_closure"
CAMPAIGN = QUAL / "enterprise_campaign"
OUT = Path(__file__).resolve().parent
MATRIX_MD = EQO / "EQO_MASTER_CLOSURE_MATRIX.md"
WBS = EQO / "EQO_MASTER_COMPLETION_WBS.json"
DAG = EQO / "EQO_MASTER_DEPENDENCY_DAG.json"
TASK_151 = EQO / "runs/ec_acceleration_03_4dc76c0e/TASK_151_ACCOUNTING.json"
FINDINGS_A = EQO / "EQO_A_REM_MASTER_FINDING_MATRIX.jsonl"
W4 = CAMPAIGN / "ECS-S3-09/W4_ACCOUNTING.jsonl"
EDER = QUAL / "enterprise_debt_register/register.jsonl"
S5_43 = CAMPAIGN / "ECS-S5-43/classification.json"

CRITERION_SECTION = "## EC-ACCELERATION-03 current evidence checkpoint"


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_criteria() -> list[dict]:
    text = MATRIX_MD.read_text(encoding="utf-8")
    start = text.index(CRITERION_SECTION)
    chunk = text[start:]
    end = chunk.find("\nEvidence packet:")
    if end > 0:
        chunk = chunk[:end]
    rows: list[dict] = []
    for line in chunk.splitlines():
        if not line.startswith("| C"):
            continue
        parts = [p.strip() for p in line.split("|") if p.strip()]
        if len(parts) < 3 or parts[0] == "ID":
            continue
        cid = parts[0]
        if not re.fullmatch(r"C\d{2}", cid):
            continue
        rows.append(
            {
                "kind": "CLOSURE_CRITERION",
                "id": cid,
                "status": parts[1],
                "evidence_summary": parts[2],
                "evidence_ref": str(MATRIX_MD.relative_to(ROOT)).replace("\\", "/"),
            }
        )
    return rows


def main() -> int:
    head = git_head()
    task151 = {r["task_id"]: r for r in load_json(TASK_151)["records"]}
    wbs_ids = {t["TASK_ID"] for t in load_json(WBS)["tasks"]}
    if len(wbs_ids) != 151 or len(task151) != 151:
        raise SystemExit(f"expected 151 WBS tasks, got wbs={len(wbs_ids)} task151={len(task151)}")
    w4 = {r["finding_id"]: r for r in load_jsonl(W4)}
    matrix_rows: list[dict] = []
    for row in load_jsonl(FINDINGS_A):
        fid = row["original_id"]
        w4r = w4.get(fid)
        status = row.get("current_status", "UNKNOWN")
        blocker = None
        evidence_ref = str(FINDINGS_A.relative_to(ROOT)).replace("\\", "/")
        if w4r:
            status = w4r.get("disposition") or w4r.get("accounting_status") or status
            evidence_ref = w4r.get("disposition_source") or evidence_ref
            blocker = w4r.get("blocker")
        matrix_rows.append(
            {
                "kind": "CAMPAIGN_A_FINDING",
                "id": fid,
                "status": status,
                "exact_blocker": blocker,
                "evidence_ref": evidence_ref,
                "matrix_status": row.get("current_status"),
            }
        )
    if len(matrix_rows) != 240:
        raise SystemExit(f"expected 240 Campaign A findings, got {len(matrix_rows)}")

    eder_rows: list[dict] = []
    for row in load_jsonl(EDER):
        eder_rows.append(
            {
                "kind": "EDER_ROW",
                "id": row["reg_id"],
                "status": row.get("lifecycle_state") or row.get("disposition") or "UNKNOWN",
                "exact_blocker": row.get("closure_blocker"),
                "evidence_ref": "docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl",
                "owner_ref": row.get("owner_ref"),
            }
        )
    if len(eder_rows) != 1073:
        raise SystemExit(f"expected 1073 EDER rows, got {len(eder_rows)}")

    wbs_rows: list[dict] = []
    for tid in sorted(wbs_ids):
        rec = task151[tid]
        wbs_rows.append(
            {
                "kind": "WBS_TASK",
                "id": tid,
                "status": rec["status"],
                "exact_blocker": rec.get("exact_blocker"),
                "evidence_ref": "docs/project/maintainers/qualification/enterprise_quality_oversight/"
                "eqo_closure/runs/ec_acceleration_03_4dc76c0e/TASK_151_ACCOUNTING.json",
                "evidence_refs": rec.get("evidence_refs"),
            }
        )

    criteria = parse_criteria()
    if len(criteria) != 25:
        raise SystemExit(f"expected 25 closure criteria rows, got {len(criteria)}")

    dep_rows: list[dict] = []
    dag = load_json(DAG)
    for edge in dag.get("edges", []):
        eid = f"{edge['from']}->{edge['to']}"
        blocker = None
        status = "ACCOUNTED"
        for end in (edge["from"], edge["to"]):
            if end not in wbs_ids:
                status = "EXACT_BLOCKER"
                blocker = f"missing WBS endpoint {end}"
        dep_rows.append(
            {
                "kind": "WBS_DEPENDENCY",
                "id": eid,
                "status": status,
                "exact_blocker": blocker,
                "evidence_ref": str(DAG.relative_to(ROOT)).replace("\\", "/"),
                "edge_kind": edge.get("kind"),
            }
        )

    all_rows = wbs_rows + matrix_rows + eder_rows + criteria + dep_rows
    summary = {
        "schema": "ecs_s5_44_completeness_matrix.v1",
        "comparison_revision": head,
        "counts": {
            "WBS_TASK": len(wbs_rows),
            "CAMPAIGN_A_FINDING": len(matrix_rows),
            "EDER_ROW": len(eder_rows),
            "CLOSURE_CRITERION": len(criteria),
            "WBS_DEPENDENCY": len(dep_rows),
            "total": len(all_rows),
        },
        "inputs": {
            "s5_43_classification_sha256": None,
            "task_151_sha256": None,
        },
    }
    if S5_43.is_file():
        import hashlib

        summary["inputs"]["s5_43_classification_sha256"] = hashlib.sha256(S5_43.read_bytes()).hexdigest()

    out_jsonl = OUT / "completeness_matrix.jsonl"
    with out_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    (OUT / "COMPLETENESS_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    md = [
        "# ECS-S5-44 completeness matrix (producer)",
        "",
        f"Comparison revision: `{head}`. Machine-readable: `completeness_matrix.jsonl`.",
        "",
        "## Counts",
        "",
        "| Kind | Count |",
        "|---|---|",
    ]
    for k, v in summary["counts"].items():
        if k != "total":
            md.append(f"| {k} | {v} |")
    md.append(f"| total | {summary['counts']['total']} |")
    md.append("")
    md.append("Statuses are taken from cited registers only; this file does not promote any item.")
    (OUT / "COMPLETENESS_MATRIX_RECORD.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary["counts"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
