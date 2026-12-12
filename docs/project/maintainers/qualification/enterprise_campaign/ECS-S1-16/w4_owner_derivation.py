# © Artur Czarnecki. All rights reserved.
"""ECS-S1-16: owner histogram of the 186 W4 findings (read-only).

Joins the finding ids of ECS-S3-09 ``W4_ACCOUNTING.jsonl`` with the EDER register rows whose ``origin.id`` is that
finding (owner_ref confirmed under OD-EQO-09=A and EC-14 D1) and with the B2 disposition owners. Writes
``W4_OWNER_DERIVATION.json`` next to this file. Invent nothing: the counts are the only output.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

QUAL = Path(__file__).resolve().parents[2]


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    w4 = {r["finding_id"] for r in rows(QUAL / "enterprise_campaign/ECS-S3-09/W4_ACCOUNTING.jsonl")}
    register = [r for r in rows(QUAL / "enterprise_debt_register/register.jsonl") if r["origin"].get("id") in w4]
    vocab = set(
        json.loads((QUAL / "enterprise_debt_register/owner_vocabulary.proposed.json").read_text(encoding="utf-8"))[
            "owner_refs"
        ]
    )
    b2 = rows(QUAL / "enterprise_quality_oversight/eqo_closure/EQO_B2_DISPOSITION.jsonl")
    by_ref = Counter(r["owner_ref"] for r in register)
    out = {
        "w4_findings": len(w4),
        "register_rows_matched": len(register),
        "owner_status": dict(Counter(r["owner_status"] for r in register)),
        "owner_ref_in_vocabulary": sum(1 for r in register if r["owner_ref"] in vocab),
        "register_owner_ref_histogram": dict(by_ref.most_common()),
        "distinct_owner_refs": len(by_ref),
        "b2_disposition_owner_histogram_top": dict(Counter(r["owner"] for r in b2).most_common(6)),
    }
    (Path(__file__).resolve().parent / "W4_OWNER_DERIVATION.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({k: out[k] for k in ("w4_findings", "register_rows_matched", "distinct_owner_refs")}))


if __name__ == "__main__":
    main()
