#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.

"""Standalone ECAP section 2.C executable (ECAP-EXEC, DP-54, T-IGX-052-E).

Evaluates the ECAP section 2.C Full Platform Current-HEAD Audit verdict from two inputs:

* ``--report``: an ENT-AUDIT-X ``enterprise_audit_report.json`` (the C1-C4 run output).
* ``--classification``: the ECAP section 13 findings classification register for that run (JSON, schema
  ``intergrax.ecap_2c_classification.v1``): ``{"schema": ..., "audit_sha": <sha>, "findings": [{"finding_id",
  "class", "disposition"?, "expires_on"?}]}``.

PASS (exit 0) only when BLOCKER = 0, unclassified = 0 and expired debt = 0 (MEP-AF2 v2.1 N6). FAIL = exit 1.
Input or FREEZE-mode contract errors = exit 2. The executable decides nothing else: it promotes, certifies and
closes nothing.

Counting rules:

* BLOCKER: a report finding with severity ``BLOCKER``, or a finding classified in a blocking section 13 class
  (section 15 admission cannot hold while it is open).
* unclassified: a report finding without a classification entry, or with a class outside section 13.
* expired debt: a ``TRACKED_FREEZE_DEBT`` entry with an empty disposition, a missing or malformed ``expires_on``
  date, or ``expires_on`` before the as-of date.
* A classification entry for a finding id absent from the report, or a duplicate entry, is a contract error.

FREEZE mode additionally requires ``audit_mode == FREEZE``, a certifying run, ``run_status == completed``, zero
skipped checks, and (when ``--expected-sha`` is given) report and register SHA equal to it (M3 identity).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from enum import IntEnum
from pathlib import Path
from typing import Any

CLASSIFICATION_SCHEMA = "intergrax.ecap_2c_classification.v1"

BLOCKING_CLASSES = frozenset(
    {
        "PROVEN_ARCHITECTURAL_DEFECT",
        "IN_SCOPE_BLOCKER",
        "MISSING_EXECUTION_EVIDENCE",
        "UNQUALIFIED_REPLACEABILITY",
        "ENVIRONMENT_TEST_ISSUE",
        "ARCHITECTURE_DECISION_REQUIRED",
    }
)
DEBT_CLASS = "TRACKED_FREEZE_DEBT"
NONBLOCKING_CLASSES = frozenset({DEBT_CLASS, "NONBLOCKING_FUTURE_IMPROVEMENT", "N/A_WITH_EVIDENCE"})
SECTION_13_CLASSES = BLOCKING_CLASSES | NONBLOCKING_CLASSES
BLOCKER_SEVERITY = "BLOCKER"


class ExitCode(IntEnum):
    PASS = 0
    FAIL = 1
    CONTRACT_ERROR = 2


class ContractError(ValueError):
    """Input that the section 2.C contract cannot evaluate."""


@dataclass(frozen=True, slots=True)
class Verdict:
    verdict: str
    mode: str
    audit_sha: str
    as_of: str
    findings_total: int
    blocker: list[str] = field(default_factory=list)
    unclassified: list[str] = field(default_factory=list)
    expired_debt: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> ExitCode:
        return ExitCode.PASS if self.verdict == "PASS" else ExitCode.FAIL


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"{path}: unreadable JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ContractError(f"{path}: top level must be an object")
    return data


def _str_field(obj: Mapping[str, Any], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where}: '{key}' must be a non-empty string")
    return value.strip()


def _check_freeze_contract(
    report: Mapping[str, Any], audit_sha: str, register_sha: str, expected_sha: str | None
) -> None:
    if report.get("audit_mode") != "FREEZE":
        raise ContractError(f"FREEZE mode needs audit_mode FREEZE, got {report.get('audit_mode')!r}")
    if report.get("certifying_run") is not True:
        raise ContractError("FREEZE mode needs a certifying run")
    manifest = report.get("execution_manifest")
    if not isinstance(manifest, Mapping):
        raise ContractError("FREEZE mode needs 'execution_manifest'")
    if manifest.get("run_status") != "completed":
        raise ContractError(f"FREEZE mode needs run_status completed, got {manifest.get('run_status')!r}")
    if manifest.get("checks_skipped") != 0:
        raise ContractError(f"FREEZE mode needs zero skipped checks, got {manifest.get('checks_skipped')!r}")
    if register_sha != audit_sha:
        raise ContractError(f"classification audit_sha {register_sha} != report current_sha {audit_sha}")
    if expected_sha is not None and audit_sha != expected_sha:
        raise ContractError(f"report current_sha {audit_sha} != expected SHA {expected_sha}")


def _debt_expired(entry: Mapping[str, Any], as_of: date) -> bool:
    disposition = entry.get("disposition")
    if not isinstance(disposition, str) or not disposition.strip():
        return True
    raw = entry.get("expires_on")
    if not isinstance(raw, str):
        return True
    try:
        expires = date.fromisoformat(raw)
    except ValueError:
        return True
    return expires < as_of


def evaluate(
    report: Mapping[str, Any],
    classification: Mapping[str, Any],
    *,
    mode: str,
    as_of: date,
    expected_sha: str | None = None,
) -> Verdict:
    """Return the section 2.C verdict; raise :class:`ContractError` on input the contract cannot evaluate."""
    audit_sha = _str_field(report, "current_sha", "report")
    if classification.get("schema") != CLASSIFICATION_SCHEMA:
        raise ContractError(f"classification schema must be {CLASSIFICATION_SCHEMA!r}")
    register_sha = _str_field(classification, "audit_sha", "classification")
    if mode == "FREEZE":
        _check_freeze_contract(report, audit_sha, register_sha, expected_sha)

    raw_findings = report.get("findings")
    if not isinstance(raw_findings, list):
        raise ContractError("report: 'findings' must be a list")
    severities: dict[str, str] = {}
    for i, item in enumerate(raw_findings):
        if not isinstance(item, Mapping):
            raise ContractError(f"report findings[{i}] must be an object")
        fid = _str_field(item, "finding_id", f"report findings[{i}]")
        if fid in severities:
            raise ContractError(f"report: duplicate finding_id {fid}")
        severities[fid] = str(item.get("severity", ""))

    raw_entries = classification.get("findings")
    if not isinstance(raw_entries, list):
        raise ContractError("classification: 'findings' must be a list")
    entries: dict[str, Mapping[str, Any]] = {}
    for i, entry in enumerate(raw_entries):
        if not isinstance(entry, Mapping):
            raise ContractError(f"classification findings[{i}] must be an object")
        fid = _str_field(entry, "finding_id", f"classification findings[{i}]")
        if fid in entries:
            raise ContractError(f"classification: duplicate finding_id {fid}")
        if fid not in severities:
            raise ContractError(f"classification: finding_id {fid} is not in the report")
        entries[fid] = entry

    blocker: list[str] = []
    unclassified: list[str] = []
    expired: list[str] = []
    for fid, severity in severities.items():
        entry = entries.get(fid)
        cls = entry.get("class") if entry is not None else None
        if severity == BLOCKER_SEVERITY or cls in BLOCKING_CLASSES:
            blocker.append(fid)
        if cls not in SECTION_13_CLASSES:
            unclassified.append(fid)
        elif cls == DEBT_CLASS and entry is not None and _debt_expired(entry, as_of):
            expired.append(fid)

    passed = not (blocker or unclassified or expired)
    return Verdict(
        verdict="PASS" if passed else "FAIL",
        mode=mode,
        audit_sha=audit_sha,
        as_of=as_of.isoformat(),
        findings_total=len(severities),
        blocker=blocker,
        unclassified=unclassified,
        expired_debt=expired,
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ECAP section 2.C (exit 0 only for PASS)")
    parser.add_argument("--report", type=Path, required=True, help="ENT-AUDIT-X enterprise_audit_report.json")
    parser.add_argument("--classification", type=Path, required=True, help="ECAP section 13 classification JSON")
    parser.add_argument("--mode", choices=("FREEZE", "FULL"), default="FREEZE")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="Debt expiry date (default: today UTC)")
    parser.add_argument("--expected-sha", default=None, help="FREEZE: required audit SHA (M3)")
    parser.add_argument("--output", type=Path, default=None, help="Also write the verdict JSON here")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    as_of: date = args.as_of or datetime.now(UTC).date()
    try:
        verdict = evaluate(
            _load_json(args.report),
            _load_json(args.classification),
            mode=args.mode,
            as_of=as_of,
            expected_sha=args.expected_sha,
        )
    except ContractError as exc:
        print(f"ECAP 2.C CONTRACT ERROR: {exc}", file=sys.stderr)
        return int(ExitCode.CONTRACT_ERROR)
    payload = json.dumps(asdict(verdict), indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    sys.stdout.write(payload)
    return int(verdict.exit_code)


if __name__ == "__main__":
    sys.exit(main())
