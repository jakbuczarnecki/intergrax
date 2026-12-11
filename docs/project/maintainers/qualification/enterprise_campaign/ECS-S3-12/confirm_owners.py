"""ECS-S3-12 evidence-debt owner confirmation record (deterministic, read-only on inputs).

Reads register.jsonl, the five owner-gap lists (EQO_E03_OPERATOR_PACKET_DRAFT.md),
owner_vocabulary.proposed.json and the existing decision records, and emits
owner_confirmation.jsonl and pending_by_owner.json. It never edits the register and
never confirms an owner: a row is CONFIRMED only when an existing decision record
covers its cohort; otherwise it is INGESTED_PENDING with an exact blocker.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]
QUAL = "docs/project/maintainers/qualification"
REGISTER = f"{QUAL}/enterprise_debt_register/register.jsonl"
VOCAB = f"{QUAL}/enterprise_debt_register/owner_vocabulary.proposed.json"
GAP_LISTS = f"{QUAL}/enterprise_quality_oversight/eqo_closure/EQO_E03_OPERATOR_PACKET_DRAFT.md"
SRC_BATCH = f"{QUAL}/enterprise_quality_oversight/eqo_closure/orchestration/EQO_ORCHESTRATION_STATE.json"
SRC_D1 = f"{QUAL}/enterprise_debt_register/README.md"


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def parse_gap_lists():
    text = read(GAP_LISTS)
    gaps = {}
    for m in re.finditer(r"^## Owner gap .{1,4} `(\w+)` \((\d+) rows\)\n(.*?)(?=^## |\Z)", text, re.M | re.S):
        ids = re.findall(r"^\| (EDER-[A-Z]-\d+) \|", m.group(3), re.M)
        assert len(ids) == int(m.group(2)), (m.group(1), len(ids))
        for i in ids:
            gaps[i] = m.group(1)
    return gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    out = Path(ap.parse_args().output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in read(REGISTER).splitlines() if line.strip()]
    vocab = set(json.loads(read(VOCAB))["owner_refs"])
    gaps = parse_gap_lists()
    assert len(gaps) == 120, len(gaps)
    state_text = read(SRC_BATCH)
    batch_ok = "OD-EQO-09" in state_text and "120 gap owners" in state_text
    d1_ok = "| D1 | Confirm `OPERATOR` as owner of all 132" in read(SRC_D1)

    recs = []
    for r in rows:
        rid, ref = r["reg_id"], r["owner_ref"]
        if rid in gaps:
            cohort, src = "GAP:" + gaps[rid], SRC_BATCH if batch_ok else None
        elif ref == "OPERATOR":
            cohort, src = "OPERATOR_ONLY", SRC_D1 if d1_ok else None
        else:
            cohort, src = "SINGLE_PROPOSED", SRC_BATCH if batch_ok else None
        blocker = None
        if cohort.startswith("GAP:") and ref in vocab and r["owner_status"] == "CONFIRMED" and src is not None:
            # OD-EQO-09=A (Operator, OP-EC-01, 2026-11-26) states "confirm 821 SINGLE_PROPOSED + 120 gap
            # owners = 941 CONFIRMED; keep 132 OPERATOR_ONLY" (941 + 132 = 1073). The register owner_ref
            # (55-ID vocabulary, owner_status CONFIRMED) was applied under that decision.
            state = "CONFIRMED"
        elif cohort.startswith("GAP:"):
            state = "INGESTED_PENDING"
            blocker = (
                f"Pending confirmation: Operator (D-2) record covering {rid} owner {ref}; the batch "
                f"decision OD-EQO-09=A did not resolve for this row."
            )
        elif ref in vocab and r["owner_status"] == "CONFIRMED" and src is not None:
            state = "CONFIRMED"
        else:
            state = "INGESTED_PENDING"
            blocker = f"Pending confirmation: Operator (D-2) record covering {rid} owner {ref}; none resolved."
        recs.append(
            {
                "reg_id": rid,
                "owner": ref,
                "co_owner_refs": r["co_owner_refs"],
                "cohort": cohort,
                "confirmation_source": src if state == "CONFIRMED" else "NONE",
                "state": state,
                "blocker": blocker,
            }
        )

    with open(out / "owner_confirmation.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for rec in recs:
            f.write(json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n")
    pend = {}
    for rec in recs:
        if rec["state"] == "INGESTED_PENDING":
            pend.setdefault(rec["owner"], []).append(rec["reg_id"])
    with open(out / "pending_by_owner.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({k: pend[k] for k in sorted(pend)}, f, indent=1, sort_keys=True)
        f.write("\n")
    ids = [x["reg_id"] for x in recs]
    states = [x["state"] for x in recs]
    print(
        json.dumps(
            {
                "rows": len(recs),
                "confirmed": states.count("CONFIRMED"),
                "pending": states.count("INGESTED_PENDING"),
                "missing": len(rows) - len(set(ids)),
                "double": len(ids) - len(set(ids)),
            }
        )
    )


if __name__ == "__main__":
    main()
