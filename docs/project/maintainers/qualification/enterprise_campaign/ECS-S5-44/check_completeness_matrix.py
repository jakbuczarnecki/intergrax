"""ECS-S5-44 gate: matrix shape, uniqueness, and negative controls."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXPECTED = {
    "WBS_TASK": 151,
    "CAMPAIGN_A_FINDING": 240,
    "EDER_ROW": 1073,
    "CLOSURE_CRITERION": 25,
}
PROMOTED = frozenset({"MET", "CLOSED", "PASS", "CLOSED_WITH_EVIDENCE"})


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def check(summary: dict, rows: list[dict]) -> tuple[str, ...]:
    violations: list[str] = []
    if summary.get("schema") != "ecs_s5_44_completeness_matrix.v1":
        violations.append("summary schema mismatch")
    counts = summary.get("counts") or {}
    by_kind: dict[str, list[dict]] = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    for kind, want in EXPECTED.items():
        have = len(by_kind.get(kind, []))
        if counts.get(kind) != want or have != want:
            violations.append(f"{kind}: expected {want}, summary={counts.get(kind)} rows={have}")
    for kind, items in by_kind.items():
        ids = [i["id"] for i in items]
        if len(ids) != len(set(ids)):
            violations.append(f"{kind}: duplicate ids")
    for row in rows:
        status = str(row.get("status") or "")
        summary_text = str(row.get("evidence_summary") or "")
        if status in PROMOTED and "PARTIALLY" in summary_text.upper():
            violations.append(f"{row.get('id')}: status {status} exceeds evidence summary")
        if row.get("kind") == "WBS_DEPENDENCY" and row.get("status") == "EXACT_BLOCKER":
            if not row.get("exact_blocker"):
                violations.append(f"{row.get('id')}: EXACT_BLOCKER without blocker text")
    return tuple(violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--summary", type=Path, default=base / "COMPLETENESS_SUMMARY.json")
    parser.add_argument("--matrix", type=Path, default=base / "completeness_matrix.jsonl")
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = load_rows(args.matrix)
    violations = check(summary, rows)
    if violations:
        for v in violations:
            print(v, file=sys.stderr)
        return 1
    print("ECS-S5-44 completeness matrix check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
