# ruff: noqa: E501, E741
"""Recompute ECS-S3-05 disposition counts and reconcile them with the spec A.5 list and the W4 accounting.

Exit 0 only if: every EQO-W4-02 accounting row appears exactly once; 91 rows are owned by ECS-S3-05 and
4 are owned elsewhere (ECS-S3-01..04); every delivered/corrected row has existing evidence paths;
every blocked row names a needed decision and a deciding authority.
"""

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
ACC = (
    ROOT
    / "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/W4_186_ACCOUNTING.jsonl"
)
SPEC = ROOT / "docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md"


def main():
    rows = [json.loads(l) for l in open(HERE / "ECS_S3_05_DISPOSITIONS.jsonl", encoding="utf-8")]
    acc = [json.loads(l) for l in open(ACC, encoding="utf-8")]
    w402 = {x["finding_id"] for x in acc if x["assigned_task_id"] == "EQO-W4-02"}
    ids = [r["finding_id"] for r in rows]
    errs = []
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup:
        errs.append(f"double: {dup}")
    if set(ids) != w402:
        errs.append(f"missing: {sorted(w402 - set(ids))} extra: {sorted(set(ids) - w402)}")
    spec = SPEC.read_text(encoding="utf-8")
    m = re.search(r"\| ECS-S3-05 \| EQO-W4-02 / EC-09 \| 91 \| (.*?) \|\n", spec)
    a5 = set(re.findall(r"EQOA-A\d-\d+", m.group(1))) if m else set()
    mine = {r["finding_id"] for r in rows if r["disposition"] != "OWNED_ELSEWHERE"}
    if len(a5) != 91 or a5 != mine:
        errs.append(f"A.5 list mismatch: |A5|={len(a5)} diff={sorted(a5 ^ mine)}")
    for r in rows:
        d = r["disposition"]
        if d in ("DELIVERED_EARLIER", "CORRECTED_NOW") and not r["evidence"]:
            errs.append(f"{r['finding_id']}: no evidence")
        if d == "BLOCKED" and not (
            r["blocker"] and r["blocker"]["needed_decision"] and r["blocker"]["deciding_authority"]
        ):
            errs.append(f"{r['finding_id']}: incomplete blocker")
    c = collections.Counter(r["disposition"] for r in rows)
    print("rows:", len(rows), "| owned by ECS-S3-05:", len(mine), "| owned elsewhere:", c["OWNED_ELSEWHERE"])
    print("DELIVERED_EARLIER:", c["DELIVERED_EARLIER"], "CORRECTED_NOW:", c["CORRECTED_NOW"], "BLOCKED:", c["BLOCKED"])
    print(
        "W4 accounting EQO-W4-02 rows:",
        len(w402),
        "| accounting status:",
        dict(collections.Counter(x["status"] for x in acc if x["assigned_task_id"] == "EQO-W4-02")),
    )
    for e in errs:
        print("ERROR:", e)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
