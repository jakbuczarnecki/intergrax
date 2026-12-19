#!/usr/bin/env python3
# (c) Artur Czarnecki. All rights reserved.
"""ECS-S3-11: deterministic mechanical classification, severity and track per debt row.

Read-only on the register. Writes a separate derivation file. Never changes status,
lifecycle_state or any register field. A missing path or missing rating yields UNKNOWN.
Severity is carried only where an authority already rated it (rubric section 3: no
severity is computed from other fields); nothing is invented.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[6]
REG_DIR = REPO / "docs/project/maintainers/qualification/enterprise_debt_register"
RATED_SOURCES = {"AUDIT_FINDING", "REGISTER_TOKEN"}
SEVERITIES = {"BLOCKER", "HIGH", "MEDIUM", "LOW", "INFO"}
UNKNOWN = "UNKNOWN"


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def path_exists(row: dict) -> bool:
    p = row.get("source_dossier_path")
    if not p:
        return False
    return (REPO / p.split("#", 1)[0]).is_file()


def derive(row: dict, log: dict[str, dict]) -> dict:
    cls = row.get("register_class")
    classification = cls if cls and path_exists(row) else UNKNOWN
    src, sev = row.get("severity_source"), row.get("severity")
    if src in RATED_SOURCES and sev in SEVERITIES:
        severity, basis = sev, src
    elif src == "OWNER_RATED" and sev in SEVERITIES and log.get(row["reg_id"], {}).get("severity") == sev:
        severity, basis = sev, "OWNER_RATED+LOG"
    else:
        severity, basis = UNKNOWN, "NO_RATING"
    nt = row.get("next_track")
    track = nt if nt and nt != "UNCLASSIFIED" else UNKNOWN
    return {
        "reg_id": row["reg_id"],
        "before": {"classification": None, "severity": sev, "track": nt},
        "after": {"classification": classification, "severity": severity, "track": track},
        "severity_basis": basis,
        "lifecycle_state": row["lifecycle_state"],
        "lifecycle_state_changed": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    rows = load(REG_DIR / "register.jsonl")
    log = {d["reg_id"]: d for d in load(REG_DIR / "severity_rating_log.jsonl")}
    out = sorted((derive(r, log) for r in rows), key=lambda d: d["reg_id"])
    body = "".join(json.dumps(d, sort_keys=True, ensure_ascii=True) + "\n" for d in out)
    delta: dict = {"rows": len(out), "closed_by_derivation": 0}
    for f in ("classification", "severity", "track"):
        delta[f] = {
            "before": dict(sorted(Counter(str(d["before"][f]) for d in out).items())),
            "after": dict(sorted(Counter(d["after"][f] for d in out).items())),
            "changed_rows": sum(d["before"][f] != d["after"][f] for d in out),
        }
    delta["unknown_rows"] = {
        f: sum(d["after"][f] == UNKNOWN for d in out) for f in ("classification", "severity", "track")
    }
    delta["register_sha256"] = hashlib.sha256((REG_DIR / "register.jsonl").read_bytes()).hexdigest()
    od = Path(a.output_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "derivation.jsonl").write_text(body, encoding="utf-8", newline="\n")
    (od / "delta.json").write_text(json.dumps(delta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
