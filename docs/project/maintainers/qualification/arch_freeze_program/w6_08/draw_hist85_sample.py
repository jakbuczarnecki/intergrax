"""AFS-W6-08 seeded HIST-85 re-judging sample draw (deterministic, re-runnable).

Usage: python draw_hist85_sample.py <repo_root> <out_jsonl>
Rule (see PREREGISTRATION.md): stratum A = every worker VALID_SCOPED_PASS_CANDIDATE;
stratum B = the FRZ-BND-01 row (disputed in A3-T03); stratum C = 14 rows drawn with
random.Random(seed) from the remaining rows sorted by frz_id, stratified is not used.
seed = sha256("AFS-W6-08|HIST-85|" + sha256(FINAL matrix file bytes)).
"""

import hashlib
import json
import random
import sys
from pathlib import Path

root = Path(sys.argv[1])
m = (
    root
    / "docs/project/maintainers/qualification/historical_certification_campaign"
    / "HISTORICAL_FRZ_85_FINAL_DISPOSITION_MATRIX.json"
)
raw = m.read_bytes()
mat_sha = hashlib.sha256(raw).hexdigest()
seed = hashlib.sha256(f"AFS-W6-08|HIST-85|{mat_sha}".encode()).hexdigest()
rows = sorted(json.loads(raw.decode("utf-8-sig"))["rows"], key=lambda r: r["frz_id"])
assert len(rows) == 85
A = [r for r in rows if r["primary_classification"] == "VALID_SCOPED_PASS_CANDIDATE"]
B = [r for r in rows if r["frz_id"] == "FRZ-BND-01" and r not in A]
rest = [r for r in rows if r not in A and r not in B]
C = random.Random(int(seed, 16)).sample(rest, 14)
out = []
C = sorted(C, key=lambda r: r["frz_id"])
for tag, grp in (("A_PASS_CANDIDATE", A), ("B_DISPUTED_A3T03", B), ("C_SEEDED_DRAW", C)):
    for r in grp:
        out.append(
            {
                "stratum": tag,
                "frz_id": r["frz_id"],
                "worker_classification": r["primary_classification"],
                "dashboard_state": r["dashboard_state"],
                "proposed_status": r["proposed_status"],
                "linked_findings": r["linked_findings"],
                "requirement": r["requirement"],
            }
        )
Path(sys.argv[2]).write_text("".join(json.dumps(o, sort_keys=True) + "\n" for o in out), encoding="utf-8")
print(json.dumps({"matrix_sha256": mat_sha, "seed": seed, "n": len(out), "A": len(A), "B": len(B), "C": len(C)}))
