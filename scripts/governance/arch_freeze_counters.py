#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# ruff: noqa: E501
"""ARCH-FREEZE FRZ counters (AFS-W7-21 evidence): a deterministic JSON report over the acceptance checklist.

``--expect entry``: outside the X-1 rows and the W8 set nothing is OPEN or BLOCKED.
``--expect closed``: only X-1 rows are still OPEN or BLOCKED (the checklist lets a live-scoped row be either).
Both also require the X-3 row to be ``N/A — WITH EVIDENCE``.

Exit codes: 0 report written (and the expectation, if any, is met); 1 expectation not met; 2 malformed documents.

The exclusion sets come from the delivery specification ``ARCH_FREEZE_DELIVERY_SPECIFICATION.md``; a test compares
X-1 and X-3 with Appendix A and the W8 set with the stage text:

* X-1: section 1.5 row X-1, Appendix A last column;
* X-3: section 1.5 row X-3, Appendix A last column;
* W8 set: section 1.8 (OPEN / BLOCKED) and the Stage W7 exit line.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from enum import StrEnum

from scripts.governance import verify_arch_freeze_plan_traceability as v


def _ids(family: str, *numbers: int) -> tuple[str, ...]:
    return tuple(f"FRZ-{family}-{n:02d}" for n in numbers)


X1_IDS = (
    *_ids("PRD", 1, 2, 3, 4, 8, 11, 12),
    *_ids("REG", 8),
    *_ids("REL", 3, 5, 8, 9, 10, 11),
    *_ids("SEC", 1, 4, 9),
    # Held-path exception: OD-AF-82 point 2, OD-AF-109 point 8.1, OD-AF-112 point 7.
    *_ids("DEBT", 2),
    *_ids("DOC", 6),
)
X3_IDS = _ids("PLG", 2)
W8_IDS = _ids("FRZ", 1, 2, 9, 10, 13)


class Expectation(StrEnum):
    ENTRY = "entry"
    CLOSED = "closed"


ALLOWED_NOT_ACCEPTED: dict[Expectation, frozenset[str]] = {
    Expectation.ENTRY: frozenset(X1_IDS) | frozenset(W8_IDS),
    Expectation.CLOSED: frozenset(X1_IDS),
}


@dataclass(frozen=True)
class OutsideAllowed:
    open: list[str]
    blocked: list[str]


@dataclass(frozen=True)
class CounterReport:
    total_rows: int
    family_count: int
    status_counts: dict[str, int]
    family_status_counts: dict[str, dict[str, int]]
    exclusion_sets: dict[str, dict[str, str]]
    outside_allowed: dict[str, OutsideAllowed]
    malformed: list[str]
    expect: str | None
    violations: list[str]


def build_report(
    expect: Expectation | None = None,
    *,
    expected_rows: int = v.EXPECTED_FRZ_ROWS,
    expected_families: int = v.EXPECTED_FRZ_FAMILIES,
) -> CounterReport:
    malformed: list[str] = []
    statuses = v._parse_checklist(malformed)
    v._matrix_crosscheck(statuses, malformed)
    classes = {fid: v._status_class(status) for fid, status in statuses.items()}
    families: dict[str, Counter[str]] = {}
    for fid, cls in classes.items():
        families.setdefault(fid.split("-")[1], Counter()).update([cls])
    if len(classes) != expected_rows:
        malformed.append(f"FRZ count expected {expected_rows} got {len(classes)}")
    if len(families) != expected_families:
        malformed.append(f"FRZ families expected {expected_families} got {len(families)}")
    for fid, cls in sorted(classes.items()):
        if cls not in v.STATUS_CLASSES:
            malformed.append(f"checklist: {fid} has unknown FRZ status '{cls}'")
    sets = {"X-1": X1_IDS, "X-3": X3_IDS, "W8": W8_IDS}
    for name, ids in sets.items():
        for fid in ids:
            if fid not in classes:
                malformed.append(f"exclusion set {name}: {fid} is not in the checklist")

    outside = {
        mode.value: OutsideAllowed(
            open=sorted(f for f, c in classes.items() if c == v.STATUS_OPEN and f not in allowed),
            blocked=sorted(f for f, c in classes.items() if c == v.STATUS_BLOCKED and f not in allowed),
        )
        for mode, allowed in ALLOWED_NOT_ACCEPTED.items()
    }
    violations: list[str] = []
    if expect is not None:
        rows = outside[expect.value]
        violations.extend(f"{fid} is OPEN outside the sets allowed at {expect.value}" for fid in rows.open)
        violations.extend(f"{fid} is BLOCKED outside the sets allowed at {expect.value}" for fid in rows.blocked)
        violations.extend(
            f"{fid} (X-3) must be {v.STATUS_NOT_APPLICABLE}, is '{classes.get(fid, 'missing')}'"
            for fid in X3_IDS
            if classes.get(fid) != v.STATUS_NOT_APPLICABLE
        )
    totals = Counter(classes.values())
    return CounterReport(
        total_rows=len(classes),
        family_count=len(families),
        status_counts={cls: totals[cls] for cls in sorted({*v.STATUS_CLASSES, *totals})},
        family_status_counts={name: dict(sorted(count.items())) for name, count in sorted(families.items())},
        exclusion_sets={name: {fid: classes.get(fid, "missing") for fid in sorted(ids)} for name, ids in sets.items()},
        outside_allowed=outside,
        malformed=malformed,
        expect=None if expect is None else expect.value,
        violations=violations,
    )


def exit_code(report: CounterReport) -> int:
    if report.malformed:
        return 2
    return 1 if report.violations else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ARCH-FREEZE FRZ counters (JSON report)")
    parser.add_argument("--expect", choices=[e.value for e in Expectation])
    args = parser.parse_args(argv)
    report = build_report(None if args.expect is None else Expectation(args.expect))
    print(json.dumps(asdict(report), indent=2, sort_keys=True))
    return exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
