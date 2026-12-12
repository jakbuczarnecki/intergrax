# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Fail a qualification run that proves nothing: no JUnit file, no collected test, a skipped test, a failure.

A pytest run that collects zero tests, or skips every test, exits 0; for a qualification set that is not a pass.
Used by the ``pt_v03`` profile of the regression gate, from the trusted workflow ref (never from the tested tree).
An argument is ``<junit>`` or ``<junit>:<expected>``: with ``expected`` (the count collected without any ``addopts``
deselection) a run that executed another number of tests fails, so a deselected test cannot hide.
Exit 0: every file has tests, none skipped, none failed, the count as expected.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def verdict(path: Path, expected: int | None = None) -> list[str]:
    """Pure over one JUnit file: the reasons it does not qualify (empty list: it does)."""
    if not path.is_file():
        return [f"{path}: JUnit file missing"]
    try:
        root = ET.parse(path).getroot()  # noqa: S314 - the file is the output of our own pytest run
    except ET.ParseError as exc:
        return [f"{path}: unreadable JUnit file ({exc})"]
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    count = lambda name: sum(int(s.get(name, 0) or 0) for s in suites)  # noqa: E731
    tests, skipped, failures, errors = count("tests"), count("skipped"), count("failures"), count("errors")
    why = []
    if tests - skipped <= 0:
        why.append(f"{path}: no test ran (tests={tests}, skipped={skipped})")
    if expected is not None and tests != expected:
        why.append(f"{path}: {tests} tests ran, {expected} were collected without deselection")
    if skipped:
        why.append(f"{path}: {skipped} skipped")
    if failures or errors:
        why.append(f"{path}: {failures} failures, {errors} errors")
    return why


def _split(arg: str) -> tuple[Path, int | None]:
    path, sep, count = arg.rpartition(":")
    return (Path(path), int(count)) if sep and count.isdigit() else (Path(arg), None)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("check_junit_nonvacuous: no JUnit file named", file=sys.stderr)
        return 2
    problems = [line for a in args for line in verdict(*_split(a))]
    for line in problems:
        print(f"FAIL: {line}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
