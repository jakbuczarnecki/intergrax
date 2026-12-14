#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""AFS-W2-03-P18: apply the register edits of the Operator-signed EDER signature records.

The records ``EDER_SIGNATURE_RECORD_*_AFS_W2_03_P18.md`` are prepared unsigned. The register edit file
``EDER_REGISTER_EDITS_AFS_W2_03_P18.jsonl`` holds, per row, the exact fields to set once the Operator has signed the
record of the row's group. This tool applies only the groups whose record carries a filled signature line at the given
commit, and only to rows that are unchanged since the edit file was prepared. It never writes a signature, a name or a
date: the signer's name comes from the signed line itself and the record commit SHA is the one given on the
command line.

Usage (from the repository root, after the Operator committed the signed records)::

    python docs/project/maintainers/qualification/arch_freeze_program/eder_triage/apply_eder_signed_records_p18.py \\
        --record-sha <40-hex commit that contains the signed records> [--dry-run]

Exit codes: 0 applied (or dry run clean), 1 refused (nothing written), 2 nothing signed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[6]
QUAL = "docs/project/maintainers/qualification"
DEFAULT_REGISTER = ROOT / QUAL / "enterprise_debt_register/register.jsonl"
DEFAULT_EDITS = Path(__file__).resolve().parent / "EDER_REGISTER_EDITS_AFS_W2_03_P18.jsonl"
SIGNATURE = re.compile(
    r"^SIGNATURE: I accept the rows of this record as stated\. Operator: (?P<name>.*?) \| Date: (?P<date>.*)$", re.M
)
DECISION = re.compile(
    r"^OPERATOR DECISION: card (?P<card>\S+) accepted as stated \| Date: (?P<date>\d{4}-\d{2}-\d{2})"
    r" \| Operator: (?P<name>.+)$",
    re.M,
)
SHA = re.compile(r"[0-9a-f]{40}")


def row_hash(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def signed_by(record_text: str) -> str | None:
    """The signer's name when the signature line is filled in (name and date) or the recorded decision line is
    present, else None."""
    decided = DECISION.search(record_text)
    if decided:
        return decided.group("name").strip()
    found = SIGNATURE.search(record_text)
    if not found:
        return None
    name, date = (found.group(k).strip().strip("_").strip() for k in ("name", "date"))
    if not name or not date or name.upper() == "REFUSED" or date.upper() == "REFUSED":
        return None
    return name


def _resolve(value: str, signer: str, record_sha: str) -> str:
    return value.replace("{SIGNER}", signer).replace("{RECORD_SHA}", record_sha)


def _fill(value: Any, signer: str, record_sha: str) -> Any:
    if isinstance(value, str):
        return _resolve(value, signer, record_sha)
    if isinstance(value, list):
        return [_fill(v, signer, record_sha) for v in value]
    return value


def _git_show(commit: str, path: str) -> str | None:
    done = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=False)
    return done.stdout.decode("utf-8") if done.returncode == 0 else None


def plan(
    edits: list[dict[str, Any]],
    rows: dict[str, dict[str, Any]],
    record_sha: str,
    read_record: Any,
    cards: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[str]]:
    """(new rows by id, signer by group, problems). Problems refuse the whole run."""
    signers: dict[str, str] = {}
    for group in sorted({e["group"] for e in edits}):
        record = next(e["record"] for e in edits if e["group"] == group)
        text = read_record(record)
        signer = signed_by(text) if text else None
        if signer:
            signers[group] = signer
    problems: list[str] = [
        f"card {c}: not signed or not accepted, refused" for c in (cards or []) if c not in signers
    ] + [f"card {c}: unknown" for c in (cards or []) if c not in {e["group"] for e in edits}]
    changed: dict[str, dict[str, Any]] = {}
    for edit in edits:
        if edit["group"] not in signers or (cards and edit["group"] not in cards):
            continue
        rid = edit["reg_id"]
        row = rows.get(rid)
        if row is None:
            problems.append(f"{rid}: not in the register")
        elif row.get("lifecycle_state") == "EXCEPTION_ACCEPTED":
            problems.append(f"{rid}: already applied (a second application is refused)")
        elif row_hash(row) != edit["base_sha256"]:
            state = row.get("lifecycle_state")
            problems.append(f"{rid}: the register row changed since the edit was prepared (state {state})")
        else:
            new = dict(row)
            for key, value in edit["set"].items():
                new[key] = _fill(value, signers[edit["group"]], record_sha)
            changed[rid] = new
    return changed, signers, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--record-sha", required=True, help="commit that contains the signed records")
    parser.add_argument("--register", type=Path, default=DEFAULT_REGISTER)
    parser.add_argument("--edits", type=Path, default=DEFAULT_EDITS)
    parser.add_argument("--cards", nargs="*", help="apply only these cards; an unsigned or unknown card is refused")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not SHA.fullmatch(args.record_sha):
        print("REFUSED: --record-sha must be a 40-hex commit SHA")
        return 1
    edits = [json.loads(x) for x in args.edits.read_text(encoding="utf-8").splitlines() if x.strip()]
    lines = args.register.read_text(encoding="utf-8").split("\n")
    rows = {json.loads(x)["reg_id"]: json.loads(x) for x in lines if x.strip()}
    read = lambda path: _git_show(args.record_sha, path)  # noqa: E731
    changed, signers, problems = plan(edits, rows, args.record_sha, read, args.cards)
    if problems:
        print("REFUSED, nothing written:")
        print("\n".join(f"  {p}" for p in problems))
        return 1
    groups = sorted({e["group"] for e in edits})
    for group in groups:
        count = sum(1 for e in edits if e["group"] == group)
        state = f"signed by {signers[group]!r}" if group in signers else "NOT SIGNED (skipped)"
        print(f"record {group}: {count} rows, {state}")
    if not changed:
        print("nothing is signed; the register is unchanged")
        return 2
    out = []
    for line in lines:
        rid = json.loads(line)["reg_id"] if line.strip() else None
        if rid in changed:
            out.append(json.dumps(changed[rid], ensure_ascii=False))
        else:
            out.append(line)
    print(f"{len(changed)} rows set to EXCEPTION_ACCEPTED" + (" (dry run, not written)" if args.dry_run else ""))
    if not args.dry_run:
        args.register.write_text("\n".join(out), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
