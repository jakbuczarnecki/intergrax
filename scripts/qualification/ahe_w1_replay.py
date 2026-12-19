# © Artur Czarnecki. All rights reserved.

"""Replay of the AHE-0006 witness commands (R01-R04) on the checked-out tree.

It runs each witness command of the SPEC once, records the exit code and pytest counts and
writes one JSON receipt bound to the HEAD commit. It issues no verdict: the receipt is evidence
that a distinct session can regenerate; certification and acceptance stay with the Operator.

    uv run python -m scripts.qualification.ahe_w1_replay --out <receipt.json> [--expect-sha <sha>]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ADS_UNIT = "tests/unit/runtime/adaptive/agent_design_search"
ADS_INTEGRATION = "tests/integration/runtime/adaptive/agent_design_search"

WITNESSES: dict[str, list[str]] = {
    "R01": [
        f"{ADS_UNIT}/test_static_gate.py",
        f"{ADS_UNIT}/test_contracts.py::test_w2_delta_requires_declared_change_scope",
    ],
    "R02": [
        f"{ADS_UNIT}/test_static_gate.py",
        f"{ADS_UNIT}/test_contracts.py::test_w2_unbounded_or_over_cap_limits_rejected",
    ],
    "R03": [
        f"{ADS_UNIT}/test_strategies.py",
        f"{ADS_UNIT}/test_static_gate.py::test_w2_each_candidate_gated_and_rejection_archived",
    ],
    "R04": [f"{ADS_UNIT}/", f"{ADS_INTEGRATION}/"],
}

_COUNTS = re.compile(r"(\d+) (passed|failed|skipped|error|errors|xfailed|xpassed)")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def run_witness(paths: list[str]) -> dict[str, object]:
    command = [sys.executable, "-m", "pytest", "-q", *paths]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    tail = done.stdout.strip().splitlines()[-1:] or [""]
    counts = {name: int(number) for number, name in _COUNTS.findall(tail[0])}
    return {"command": " ".join(["pytest", "-q", *paths]), "exit": done.returncode, "counts": counts}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ahe_w1_replay")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-sha", default=None)
    args = parser.parse_args(argv)
    head = _git("rev-parse", "HEAD")
    if args.expect_sha and head != args.expect_sha:
        print(f"HEAD {head} differs from expected {args.expect_sha}", file=sys.stderr)
        return 2
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    receipt = {
        "head": head,
        "tree": _git("rev-parse", "HEAD^{tree}"),
        "tracked_tree_dirty": dirty,
        "witnesses": {key: run_witness(paths) for key, paths in WITNESSES.items()},
    }
    receipt["all_exit_zero"] = all(item["exit"] == 0 for item in receipt["witnesses"].values())  # type: ignore[union-attr]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if receipt["all_exit_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
