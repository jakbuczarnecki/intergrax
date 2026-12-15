"""ECS-S5-44: honest §4.1 P3 milestone gap summary (producer diagnostic, not acceptance)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

SCOPED_KINDS = ("WBS_TASK", "CAMPAIGN_A_FINDING", "EDER_ROW")
# Statuses cited in EC_PRODUCT_COMPLETE_RECORD as blocking product-complete semantics.
EC_OWNED_NON_TERMINAL = frozenset({"PARTIAL", "BLOCKED", "EXECUTED_PENDING_AUDIT"})
CLOSURE_PROMOTED = frozenset({"MET", "CLOSED", "PASS", "CLOSED_WITH_EVIDENCE"})


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows: list[dict], comparison_revision: str) -> dict:
    scoped = [r for r in rows if r.get("kind") in SCOPED_KINDS]
    status_by_kind: dict[str, Counter[str]] = {k: Counter() for k in SCOPED_KINDS}
    for row in scoped:
        status_by_kind[row["kind"]][str(row.get("status") or "")] += 1
    ec_non_terminal = [
        {"kind": r["kind"], "id": r["id"], "status": r.get("status")}
        for r in scoped
        if str(r.get("status") or "") in EC_OWNED_NON_TERMINAL
    ]
    closure = [r for r in rows if r.get("kind") == "CLOSURE_CRITERION"]
    closure_promoted = sum(1 for r in closure if str(r.get("status") or "") in CLOSURE_PROMOTED)
    return {
        "schema": "ecs_s5_44_p3_product_complete_gap.v1",
        "comparison_revision": comparison_revision,
        "scoped_counts": {k: sum(status_by_kind[k].values()) for k in SCOPED_KINDS},
        "ec_owned_non_terminal_statuses": sorted(EC_OWNED_NON_TERMINAL),
        "ec_owned_non_terminal_count": len(ec_non_terminal),
        "ec_owned_non_terminal_sample": ec_non_terminal[:25],
        "status_histogram": {k: dict(status_by_kind[k]) for k in SCOPED_KINDS},
        "closure_criterion_promoted_count": closure_promoted,
        "closure_criterion_total": len(closure),
        "p3_milestone_posture": "NOT_MET" if ec_non_terminal else "CHECK_INDEPENDENTLY",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent
    parser.add_argument("--matrix", type=Path, default=base / "completeness_matrix.jsonl")
    parser.add_argument("--summary", type=Path, default=base / "COMPLETENESS_SUMMARY.json")
    parser.add_argument("--output", type=Path, default=base / "P3_PRODUCT_COMPLETE_GAP.json")
    args = parser.parse_args(argv)
    cmp_rev = json.loads(args.summary.read_text(encoding="utf-8")).get("comparison_revision", "")
    payload = summarize(load_rows(args.matrix), cmp_rev)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "p3_milestone_posture": payload["p3_milestone_posture"],
                "ec_owned_non_terminal_count": payload["ec_owned_non_terminal_count"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
