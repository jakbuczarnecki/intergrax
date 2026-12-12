#!/usr/bin/env python3
"""Verify IIAC policy activation (fail-closed).

Modes:
  default and --require-in-force
      exit 0 only when status is IN_FORCE and every activation proof passes.
  --expect-not-in-force
      exit 0 only when the policy is inactive and states no active certification claim.
  --require-product-certified [--candidate-sha SHA]
      exit 0 only when the policy is valid AND the candidate (default HEAD) has no product
      path change since product_qualification_sha; exit 3 = NOT_CERTIFIED, exit 1 = policy invalid.

Exit 0 of the default / --require-in-force modes means "policy valid" only. A second line always
reports the product qualification state of HEAD; it never says CERTIFIED unless it is.

The canonical record is expected to stay NOT_IN_FORCE until a separate
certification session. This script does not edit that record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts.governance.iiac_activation_gate import (
    CANONICAL_RECORD,
    STATE_CERTIFIED,
    STATE_POLICY_INVALID,
    evaluate_activation,
    evaluate_candidate_qualification,
    product_qualification_state,
)
from scripts.governance.iiac_common import REPO


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--require-in-force",
        action="store_true",
        help="Exit 0 only when the policy is IN_FORCE and activation evidence is valid",
    )
    mode.add_argument(
        "--expect-not-in-force",
        action="store_true",
        help="Exit 0 only when the policy is inactive and makes no active certification claim",
    )
    mode.add_argument(
        "--require-product-certified",
        action="store_true",
        help="Exit 0 only when policy is valid and the candidate has no product change since product_qualification_sha",
    )
    parser.add_argument(
        "--candidate-sha",
        default="HEAD",
        help="Candidate commit for --require-product-certified (default HEAD)",
    )
    parser.add_argument(
        "--activation-record",
        type=Path,
        default=CANONICAL_RECORD,
        help="Activation record JSON (defaults to the canonical policy record)",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=REPO,
        help="Git repository used for exact-SHA checks",
    )
    parser.add_argument(
        "--evidence-root",
        type=Path,
        default=None,
        help="Fixture-only evidence root. Rejected for the canonical activation record",
    )
    args = parser.parse_args(argv)

    record_path = args.activation_record if args.activation_record.is_absolute() else args.repo / args.activation_record
    repo = args.repo.resolve()
    if args.evidence_root is not None and record_path.resolve() == CANONICAL_RECORD.resolve():
        print(
            "IIAC policy activation: FAIL\n  - evidence-root override is forbidden for the canonical record",
            file=sys.stderr,
        )
        return 1
    if not record_path.is_file():
        print("IIAC policy activation: FAIL\n  - activation record is missing", file=sys.stderr)
        return 1
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"IIAC policy activation: FAIL\n  - malformed activation record: {exc}", file=sys.stderr)
        return 1
    if not isinstance(record, dict):
        print("IIAC policy activation: FAIL\n  - activation record must be a JSON object", file=sys.stderr)
        return 1

    if args.require_product_certified:
        state, state_errors = evaluate_candidate_qualification(
            record,
            repo=repo,
            record_path=record_path,
            evidence_root=args.evidence_root,
            candidate_sha=args.candidate_sha,
        )
        if state == STATE_CERTIFIED:
            print(f"IIAC product qualification @ {args.candidate_sha}: {state}")
            return 0
        print(f"IIAC product qualification @ {args.candidate_sha}: {state}", file=sys.stderr)
        for err in state_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1 if state == STATE_POLICY_INVALID else 3

    require = not args.expect_not_in_force
    errors = evaluate_activation(
        record,
        repo=repo,
        record_path=record_path,
        evidence_root=args.evidence_root,
        require_in_force=require,
    )
    if errors:
        print("IIAC policy activation: FAIL", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    status = str(record.get("status") or "").upper()
    if require:
        version = record.get("policy_version")
        print(f"IIAC policy activation: IN_FORCE @ {version} from {record.get('effective_from_sha')}")
        state, state_errors = product_qualification_state(record, repo=repo, candidate_sha="HEAD")
        if state == STATE_CERTIFIED:
            print(f"IIAC product qualification @ HEAD: {state}")
        else:
            count = sum(1 for err in state_errors if err.startswith("ACT-C01"))
            detail = (
                f"{count} product paths since {record.get('product_qualification_sha')}"
                if count or not state_errors or not state_errors[0].startswith(("ACT-C02", "ACT-C03", "ACT-C04"))
                else state_errors[0].split(" ", 1)[0]
            )
            print(f"IIAC product qualification @ HEAD: {state} ({detail})")
    else:
        print(f"IIAC policy activation: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
