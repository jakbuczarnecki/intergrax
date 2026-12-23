#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501
"""ARCH-FREEZE SHA ladder check (spec N1, N2, AFS-W7-23): a JSON report over ``ARCH_FREEZE_SHA_LADDER.md``.

Lists the ladder rows with their SHAs, which N1 rows are recorded and whether each SHA is an ancestor of ``--head``.
Executable identity is not re-implemented here: the report prints the existing verifier's command per ladder SHA.

Report only by default. ``--require ROW,ROW`` makes a missing or non-ancestor required row exit 1.
Exit 2: the ladder cannot be read (no table, duplicate row, unknown ``--require`` name).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_LADDER = _REPO / "docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md"

# Spec section 4, N1: the rungs that have a ladder row name.
N1_ROWS = (
    "AUDIT_BASELINE_2",
    "G2",
    "R",
    "FCS",
    "M3",
    "FREEZE_CERTIFICATION_SHA",
    "TEST_EXECUTION_SHA",
    "AUDIT_EXECUTION_SHA",
    "EVIDENCE_PUBLICATION_SHA",
    "CERTIFICATION_PUBLICATION_SHA",
    "FORMAL_CLOSURE_PUBLICATION_SHA",
)
# N1 also names these; the specification defines no ladder row name for them, so they are not checked here.
N1_WITHOUT_ROW_NAME = ("RB-2 phases", "pre-freeze ENT baseline", "post-freeze ENT baseline")
_M3_EQUAL_ROWS = ("M3", "FREEZE_CERTIFICATION_SHA", "TEST_EXECUTION_SHA")
_SHA_RE = re.compile(r"[0-9a-f]{40}(?![0-9a-f])")
_HEADER = "| Field | SHA / value | Status |"


class Ancestry(StrEnum):
    ANCESTOR = "ancestor"
    NOT_ANCESTOR = "not_ancestor"
    UNVERIFIABLE = "unverifiable"
    NO_SHA = "no_sha"


@dataclass(frozen=True)
class LadderRow:
    name: str
    sha: str | None
    ancestry: Ancestry
    identity_command: str | None


@dataclass(frozen=True)
class LadderReport:
    head: str
    rows: list[LadderRow]
    n1_present: list[str]
    n1_missing: list[str]
    n1_without_row_name: list[str]
    violations: list[str]


def parse_ladder(text: str) -> list[tuple[str, str | None]]:
    """(row name, 40-hex SHA or None) for every row of the ladder table."""
    rows: list[tuple[str, str | None]] = []
    in_table = False
    for line in text.splitlines():
        if line.strip() == _HEADER:
            in_table = True
            continue
        if not line.startswith("|"):
            in_table = False
            continue
        if not in_table:
            continue
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) < 2 or set(cells[0]) <= set("-: "):
            continue
        sha = _SHA_RE.match(cells[1].strip("`* "))
        rows.append((cells[0], None if sha is None else sha.group(0)))
    names = [name for name, _ in rows]
    if not rows:
        raise ValueError(f"no ladder table with header {_HEADER!r}")
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate ladder rows: {duplicates}")
    return rows


def _ancestry(repo: Path, sha: str | None, head: str) -> Ancestry:
    if sha is None:
        return Ancestry.NO_SHA
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, head], cwd=repo, capture_output=True, check=False
    )
    if result.returncode == 0:
        return Ancestry.ANCESTOR
    return Ancestry.NOT_ANCESTOR if result.returncode == 1 else Ancestry.UNVERIFIABLE


def _identity_command(m3: str | None, sha: str | None) -> str | None:
    if m3 is None or sha is None:
        return None
    return (
        "uv run python scripts/qualification/verify_ebh7_p03_immutable_evidence.py --mode identity "
        f"--test-execution-sha {m3} --evidence-publication-sha {sha} --replay-head-sha {sha}"
    )


def build_report(text: str, *, repo: Path = _REPO, head: str = "HEAD", require: tuple[str, ...] = ()) -> LadderReport:
    parsed = parse_ladder(text)
    shas = dict(parsed)
    unknown = sorted(set(require) - set(N1_ROWS) - set(shas))
    if unknown:
        raise ValueError(f"unknown --require rows: {unknown}")
    rows = [
        LadderRow(name, sha, _ancestry(repo, sha, head), _identity_command(shas.get("M3"), sha)) for name, sha in parsed
    ]
    by_name = {row.name: row for row in rows}
    violations: list[str] = []
    for name in require:
        row = by_name.get(name)
        if row is None or row.sha is None:
            violations.append(f"required row {name} is missing")
        elif row.ancestry is not Ancestry.ANCESTOR:
            violations.append(f"required row {name}: {row.sha} is {row.ancestry.value} of {head}")
    if set(require) & set(_M3_EQUAL_ROWS) and len({shas.get(n) for n in _M3_EQUAL_ROWS}) != 1:
        violations.append(f"{', '.join(_M3_EQUAL_ROWS)} do not record one SHA")
    present = [name for name in N1_ROWS if shas.get(name) is not None]
    return LadderReport(
        head=head,
        rows=rows,
        n1_present=present,
        n1_missing=[name for name in N1_ROWS if name not in present],
        n1_without_row_name=list(N1_WITHOUT_ROW_NAME),
        violations=violations,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ARCH-FREEZE SHA ladder check (JSON report)")
    parser.add_argument("--head", default="HEAD")
    parser.add_argument("--require", default="", help="comma separated ladder row names")
    args = parser.parse_args(argv)
    require = tuple(name.strip() for name in args.require.split(",") if name.strip())
    try:
        report = build_report(_LADDER.read_text(encoding="utf-8"), head=args.head, require=require)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return 1 if report.violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
