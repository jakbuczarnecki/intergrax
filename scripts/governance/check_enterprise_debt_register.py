#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""PT-R02: enterprise debt register integrity check (read-only).

Readiness gaps that the schema allows (ingested, unrated or unowned rows) are not findings.
Git evidence pointers are not resolved.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTER_DIR = REPO_ROOT / "docs/project/maintainers/qualification/enterprise_debt_register"

_SCHEMA = "register_schema.json"
_REGISTER = "register.jsonl"
_RECONCILIATION = "reconciliation.json"
_VOCABULARY = "owner_vocabulary.proposed.json"

Row = Mapping[str, Any]


def _parse_rows(text: str, findings: list[str]) -> list[tuple[int, Row]]:
    rows: list[tuple[int, Row]] = []
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            rows.append((number, value))
        else:
            findings.append(f"line {number}: not a JSON object")
    return rows


def _check_schema(rows: Sequence[tuple[int, Row]], schema: Row, findings: list[str]) -> None:
    validator = Draft202012Validator(schema)
    for number, row in rows:
        findings.extend(
            f"line {number}: schema: {error.json_path}: {error.message[:200]}" for error in validator.iter_errors(row)
        )


def _check_identity(rows: Sequence[tuple[int, Row]], findings: list[str]) -> None:
    reg_ids: set[str] = set()
    origin_ids: set[str] = set()
    for number, row in rows:
        reg_id = row.get("reg_id")
        if isinstance(reg_id, str):
            if reg_id in reg_ids:
                findings.append(f"line {number}: duplicate reg_id {reg_id!r}")
            reg_ids.add(reg_id)
        origin = row.get("origin")
        origin_id = origin.get("id") if isinstance(origin, dict) else None
        if isinstance(origin_id, str) and row.get("lifecycle_state") != "SUPERSEDED":
            if origin_id in origin_ids:
                findings.append(f"line {number}: duplicate origin.id {origin_id!r}")
            origin_ids.add(origin_id)


def _check_counts(row_count: int, reconciliation: Row, findings: list[str]) -> None:
    total = reconciliation.get("rows_total")
    by_basis = reconciliation.get("rows_by_basis")
    basis_sum = (
        sum(by_basis.values())
        if isinstance(by_basis, dict) and all(isinstance(v, int) for v in by_basis.values())
        else None
    )
    if not total == row_count == basis_sum:
        findings.append(
            f"reconciliation counts differ: rows_total={total}, rows={row_count}, sum(rows_by_basis)={basis_sum}"
        )


def _check_closure_and_owner(rows: Sequence[tuple[int, Row]], owner_refs: Sequence[str], findings: list[str]) -> None:
    for number, row in rows:
        if row.get("lifecycle_state") == "CLOSED" and row.get("reviewed_by") == row.get("closed_by"):
            findings.append(f"line {number}: reviewed_by must differ from closed_by")
        owner_ref = row.get("owner_ref")
        if owner_ref is not None and owner_ref not in owner_refs:
            findings.append(f"line {number}: unknown owner_ref {owner_ref!r}")


def check_register_dir(directory: Path) -> list[str]:
    """Return the sorted findings for the register in ``directory``."""
    texts: dict[str, str] = {}
    findings: list[str] = []
    for name in (_SCHEMA, _REGISTER, _RECONCILIATION, _VOCABULARY):
        path = directory / name
        if path.is_file():
            texts[name] = path.read_text(encoding="utf-8")
        else:
            findings.append(f"missing file: {name}")
    if findings:
        return sorted(findings)

    documents: dict[str, Row] = {}
    for name in (_SCHEMA, _RECONCILIATION, _VOCABULARY):
        try:
            value = json.loads(texts[name])
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            documents[name] = value
        else:
            findings.append(f"{name}: not a JSON object")
    if findings:
        return sorted(findings)
    owner_refs = documents[_VOCABULARY].get("owner_refs")
    if not isinstance(owner_refs, list):
        return [f"{_VOCABULARY}: owner_refs is not a list"]

    rows = _parse_rows(texts[_REGISTER], findings)
    # Rows that failed to parse still count as register rows.
    row_count = sum(1 for line in texts[_REGISTER].split("\n") if line.strip())
    _check_schema(rows, documents[_SCHEMA], findings)
    _check_identity(rows, findings)
    _check_counts(row_count, documents[_RECONCILIATION], findings)
    _check_closure_and_owner(rows, owner_refs, findings)
    return sorted(findings)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-dir", type=Path, default=DEFAULT_REGISTER_DIR)
    findings = check_register_dir(parser.parse_args(argv).register_dir)
    if findings:
        for finding in findings:
            print(finding, file=sys.stderr)
        return 1
    print("OK: enterprise debt register check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
