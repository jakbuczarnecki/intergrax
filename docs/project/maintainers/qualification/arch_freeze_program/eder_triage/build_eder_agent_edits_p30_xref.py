"""AFS-W2-03-P30 follow-up: source_evidence edits for six accepted rows (identity cross-reference).

The ECS-S3-14 checker matches the origin id of a row in the files cited in source_evidence.
The Operator record names the rows by reg_id only; the agent-written cross-reference table in
EDER_AGENT_FOLLOWUP_RECORD_AFS_W2_03_P30.md connects reg_id and origin id. Both files are cited.
The table decides nothing; the decision is the Operator record. Only source_evidence changes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apply_eder_agent_edits_p30 import DEFAULT_REGISTER, row_hash

HERE = Path(__file__).resolve().parent
OUT = HERE / "EDER_REGISTER_EDITS_AFS_W2_03_P30_XREF.jsonl"
D = "docs/project/maintainers/qualification/"
T = D + "arch_freeze_program/eder_triage/"
OP = T + "EDER_OPERATOR_REGISTER_RECORD_AFS_W2_03_P30_B.md@" + "cdf5fe6bd696d34452092cb92b2d2a52a1b7b137"
XR = T + "EDER_AGENT_FOLLOWUP_RECORD_AFS_W2_03_P30.md@" + "3a3c7ea10892a7f64318aac522bf792329b12982"
OPD = D + "enterprise_campaign/OPERATOR_DECISIONS_2026-12-14.md@cdf5fe6bd696d34452092cb92b2d2a52a1b7b137"
# reg_id -> (operator record line, cross-reference table line, extra)
ROWS = {
    "EDER-F-0019": (29, 82, None),
    "EDER-F-0020": (30, 83, 74),
    "EDER-F-0196": (24, 84, None),
    "EDER-F-0204": (25, 85, None),
    "EDER-D-0535": (22, 86, None),
    "EDER-D-0562": (23, 87, None),
}


def build(rows: dict[str, dict]) -> list[dict]:
    edits = []
    for rid, (op, xr, opd) in ROWS.items():
        add = [f"{OP}:{op}", f"{XR}:{xr}"] + ([f"{OPD}:{opd}"] if opd else [])
        row = rows[rid]
        edits.append(
            {
                "base_sha256": row_hash(row),
                "group": "AGENT_XREF",
                "reg_id": rid,
                "set": {"source_evidence": [*row["source_evidence"], *add]},
            }
        )
    return edits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    lines = DEFAULT_REGISTER.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    edits = build(rows)
    print(f"{len(edits)} rows")
    if args.write:
        OUT.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in edits), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
